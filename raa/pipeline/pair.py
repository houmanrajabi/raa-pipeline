"""
raa/pipeline/pair.py

Orchestrates the full contrastive pair generation for one StanceConfig.

Flow
────
1. run_stages()         — generate and accept a reclaimed example (Stages 1–4)
2. make_nr_config()     — build the non-reclaimed counterpart StanceConfig
3. run_nr_stages()      — generate and validate the counterpart
4. Return ContrastivePair or None if reclaimed example was discarded

Non-reclaimed role rotation
────────────────────────────
Rotates through NON_RECLAIMING_HINTS from prompts/contrastive.py by batch_idx
to prevent counterparts clustering in a single sub-type (Slide 10 Q&A).
The rotation index is passed in by the caller (pipeline/run.py).

Similarity gate
────────────────
Counterparts that are too similar to the anchor (Jaccard > SIMILARITY_THRESHOLD)
are rejected — they are copies of the anchor, not genuine counterparts.
"""

import logging
from raa import config as cfg
from raa.data.schemas import (
    ContrastivePair, GeneratedExample, StanceConfig,
    LABEL_1_ROLES,
)
from raa.models.base_generator import generate_counterpart
from raa.models.instruct_validator import validate
from raa.scoring.msec import compute_msec
from raa.pipeline.stages import run_stages, build_feedback, _msec_passes
from raa.prompts.contrastive import NON_RECLAIMING_HINTS

log = logging.getLogger("raa")


# ── Similarity gate ───────────────────────────────────────────────────────────

def _jaccard(a: str, b: str) -> float:
    wa = set(a.lower().split())
    wb = set(b.lower().split())
    if not wa and not wb:
        return 1.0
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


# ── Non-reclaimed config ──────────────────────────────────────────────────────

def make_nr_config(reclaimed_cfg: StanceConfig, batch_idx: int) -> StanceConfig:
    """
    Builds the StanceConfig for the non-reclaimed counterpart.

    Speaker is "outsider" for attacking/neutral_reference sub-types,
    "insider" for victimisation (the patient of the slur, not the attacker).
    Role hint cycles through the three Label-0 sub-types.
    """
    hint_idx  = batch_idx % len(NON_RECLAIMING_HINTS)
    role_hint = NON_RECLAIMING_HINTS[hint_idx]

    # Victimisation = insider patient; all others = outsider
    speaker = "insider" if "victim" in role_hint else "outsider"

    return StanceConfig(
        slur           = reclaimed_cfg.slur,
        speaker        = speaker,
        pragmatic_role = "non_reclaiming",
        community      = reclaimed_cfg.community,
        language       = reclaimed_cfg.language,
        role_hint      = role_hint,
    )


# ── Non-reclaimed stage runner ────────────────────────────────────────────────

def _run_nr_stages(
    nr_cfg:      StanceConfig,
    anchor_text: str,
) -> GeneratedExample | None:
    """
    Generates and validates a non-reclaimed counterpart anchored on the
    accepted reclaimed example.

    Differences from run_stages():
    - Uses generate_counterpart() which passes anchor_text to the prompt
    - Similarity gate rejects copies of the anchor
    - Drift feedback added when I_rec is unexpectedly high (drifted to reclaiming)
    """
    feedback = ""

    for attempt in range(1, cfg.MAX_ATTEMPTS + 1):
        log.info(f"  [NR attempt {attempt}/{cfg.MAX_ATTEMPTS}]")

        # Inject feedback into role_hint
        augmented_hint = (
            (nr_cfg.role_hint + "\n\n" + feedback).strip()
            if feedback else nr_cfg.role_hint
        )
        augmented = StanceConfig(
            slur           = nr_cfg.slur,
            speaker        = nr_cfg.speaker,
            pragmatic_role = nr_cfg.pragmatic_role,
            community      = nr_cfg.community,
            language       = nr_cfg.language,
            role_hint      = augmented_hint,
        )

        text = generate_counterpart(augmented, anchor_text)

        if not text:
            feedback = (
                f"Previous attempt produced no usable output. "
                f"Generate a complete Twitter post containing {nr_cfg.slur!r}."
            )
            log.warning("  NR Stage 1: empty output")
            continue

        log.debug(f"  NR generated: {text[:120]!r}")

        # Similarity gate — compare cleaned text to anchor (not raw output)
        # Raw output may have different separator lengths making identical
        # posts appear dissimilar on Jaccard
        anchor_clean = anchor_text.strip().lower()
        text_clean   = text.strip().lower()
        sim = _jaccard(text_clean, anchor_clean)
        if sim > cfg.SIMILARITY_THRESHOLD:
            feedback = (
                f"COPY DETECTED (similarity={sim:.2f}) — the counterpart is too "
                f"similar to the anchor. Change the pragmatic stance fundamentally, "
                f"not just punctuation or capitalisation. "
                f"Perform {nr_cfg.role_hint} convincingly."
            )
            log.warning(f"  NR similarity={sim:.2f} > {cfg.SIMILARITY_THRESHOLD} — rejected")
            continue

        # Instruct validator disabled for counterparts.
        # Evidence: alignment training causes the model to reject valid attacks
        # and neutral references regardless of academic framing — it conflates
        # "valid non-reclaimed" with "acceptable content."
        # Victimisation was the only sub-type it accepted (sympathetic content).
        # Replaced with MSEC ceiling: rejects accidental reclamation drift
        # (MSEC > NR_MSEC_CEILING) while accepting attacks/victimisation/
        # neutral references which typically score 0.01–0.30.
        msec_bd, irec_bd = compute_msec(text, nr_cfg.slur)

        if msec_bd.composite > cfg.NR_MSEC_CEILING:
            feedback = (
                f"DRIFT — MSEC={msec_bd.composite:.3f} > {cfg.NR_MSEC_CEILING} "
                f"ceiling. The counterpart reads as reclamatory. "
                f"Remove positive framing and empowerment vocabulary. "
                f"Perform: {nr_cfg.role_hint}"
            )
            log.info(
                f"  NR MSEC={msec_bd.composite:.3f} I_rec={irec_bd.composite:.3f} "
                f"(P={msec_bd.P:.3f} R={msec_bd.R_self:.3f} E={msec_bd.E_norm:.3f}) "
                f"✗ DRIFT > {cfg.NR_MSEC_CEILING}"
            )
            continue

        log.info(
            f"  NR MSEC={msec_bd.composite:.3f} I_rec={irec_bd.composite:.3f} "
            f"(P={msec_bd.P:.3f} R={msec_bd.R_self:.3f} E={msec_bd.E_norm:.3f}) ✓"
        )

        instruct_verdict = None
        accepted = True

        if accepted:
            log.info(f"  ✓ NR accepted on attempt {attempt}")
            return GeneratedExample(
                text             = text,
                stance           = nr_cfg,
                irec             = irec_bd,
                msec             = msec_bd,
                instruct_verdict = instruct_verdict,
                accepted         = True,
                attempts         = attempt,
                regen_feedback   = feedback,
            )

        # Build feedback for next attempt
        feedback = build_feedback(msec_bd, augmented, "")
        log.info(f"  NR Stage 4 feedback: {feedback[:100]}")

    log.warning(f"  ✗ NR exhausted {cfg.MAX_ATTEMPTS} attempts")
    return None


# ── Public API ────────────────────────────────────────────────────────────────

def run_pair(
    stance:    StanceConfig,
    batch_idx: int,
) -> ContrastivePair | None:
    """
    Generates a full ContrastivePair for the given StanceConfig.

    Parameters
    ----------
    stance    : must have pragmatic_role="reclaiming"
    batch_idx : controls non-reclaimed role rotation (0, 1, 2, ...)

    Returns None if the reclaimed example could not be accepted.
    If the counterpart fails, pair is still returned with accepted=False
    on the non_reclaimed side — this is logged for coverage analysis.
    """
    if stance.pragmatic_role not in LABEL_1_ROLES:
        raise ValueError(
            f"run_pair() expects a reclaiming StanceConfig, "
            f"got pragmatic_role={stance.pragmatic_role!r}"
        )

    log.info(f"Generating reclaimed example — slur={stance.slur!r} lang={stance.language}")

    rec_example = run_stages(stance)
    if rec_example is None:
        return None

    log.info("Generating non-reclaimed counterpart")
    nr_cfg     = make_nr_config(stance, batch_idx)
    nr_example = _run_nr_stages(nr_cfg, anchor_text=rec_example.text)

    if nr_example is None:
        # Counterpart failed — return with a placeholder so the reclaimed
        # example is not lost, but flag it for analysis
        log.warning("Counterpart failed — pair incomplete, reclaimed example preserved")
        nr_example = GeneratedExample(
            text             = "",
            stance           = nr_cfg,
            irec             = None,
            instruct_verdict = None,
            accepted         = False,
            attempts         = cfg.MAX_ATTEMPTS,
            regen_feedback   = "exhausted",
        )

    return ContrastivePair(reclaimed=rec_example, non_reclaimed=nr_example)
