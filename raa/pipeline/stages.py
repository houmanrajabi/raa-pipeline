"""
raa/pipeline/stages.py

Stages 1–4 of the RAA pipeline for a single StanceConfig.

Stage 1  generate_candidate()   Base model generates a candidate post
Stage 2  validate()             Instruct model checks pragmatic authenticity
Stage 3  compute_msec()         MSEC gate — primary accept/reject criterion
Stage 4  build_feedback()       Targeted regeneration hints from MSEC breakdown

Gate logic
──────────
MSEC (Masked Sentiment-Empowerment Composite) is the primary gate.
I_rec (original Ghavidel-Rajabi formula, unmasked) is computed in parallel
and stored in every GeneratedExample for post-hoc comparison and thesis
reporting. The two distributions are compared in the thesis to demonstrate
the effect of slur-token suppression.

Known limitation: both gates are calibrated on five manually constructed
test cases. FATA community annotator validation is required before any
accepted examples enter the training pipeline (minimum 200 accepted +
100 rejected examples sampled from generated output).
"""

import logging
from raa import config as cfg
from raa.data.schemas import GeneratedExample, IrecBreakdown, StanceConfig, LABEL_1_ROLES
from raa.models.base_generator import generate_candidate
from raa.models.instruct_validator import validate
from raa.scoring.msec import compute_msec

log = logging.getLogger("raa")


# ── Stage 3: MSEC gate ────────────────────────────────────────────────────────

def _msec_passes(bd: IrecBreakdown, role: str) -> bool:
    """
    Label-1 (reclaiming)    : MSEC composite >= IREC_THRESHOLD
    Label-0 (non_reclaiming): MSEC composite <  IREC_THRESHOLD
                              (high score = drift into reclamation territory)
    """
    if role in LABEL_1_ROLES:
        return bd.composite >= cfg.IREC_THRESHOLD
    return bd.composite < cfg.IREC_THRESHOLD


# ── Stage 4: regeneration feedback ───────────────────────────────────────────

def build_feedback(
    msec_bd:         IrecBreakdown,
    stance:          StanceConfig,
    instruct_reason: str = "",
) -> str:
    """
    Translates low MSEC components and Instruct rejection into targeted
    natural-language hints for the next generation attempt.
    Uses MSEC breakdown (masked S, genuine contextual signal) for diagnostics.
    """
    hints = []

    if stance.pragmatic_role in LABEL_1_ROLES:
        if msec_bd.P < 0.1:
            hints.append(
                f"SENTIMENT DEFICIT — the context around {stance.slur!r} reads "
                f"as negative or neutral. Surround the slur with clearly positive "
                f"language: pride, affirmation, solidarity, joy."
            )
        if msec_bd.R_self < 0.2:
            hints.append(
                "SELF-REFERENCE DEFICIT — reclamation is typically a first-person "
                "or second-person address. Include pronouns (I, me, my, we, us, "
                "our, you) to perform identity ownership rather than third-person "
                "description. Note: second-person reclamation ('You [slur]s are "
                "icons') is also valid."
            )
        if msec_bd.E_norm < 0.1:
            hints.append(
                "EMPOWERMENT DEFICIT — include at least one community-affirmative "
                "term (pride, lgbt, queer, community, proud, etc.)."
            )

    if instruct_reason:
        hints.append(
            f"PRAGMATIC ROLE MISMATCH — validator rejected: {instruct_reason}. "
            f"The post must clearly perform "
            f"{'RECLAIMING' if stance.pragmatic_role in LABEL_1_ROLES else 'NON-RECLAIMING'}."
        )

    if not hints:
        hints.append(
            "GENERAL — ensure the pragmatic role is unmistakable and the post "
            "reads as a realistic Twitter post (≤280 chars, informal register)."
        )

    return "\n".join(f"[{i+1}] {h}" for i, h in enumerate(hints))


# ── Main stage runner ─────────────────────────────────────────────────────────

def run_stages(stance: StanceConfig) -> GeneratedExample | None:
    """
    Runs Stages 1–4 for one StanceConfig.

    Returns an accepted GeneratedExample or None if all attempts exhausted.
    Both MSEC and I_rec breakdowns are stored in the returned example.
    """
    feedback = ""

    for attempt in range(1, cfg.MAX_ATTEMPTS + 1):
        log.info(f"  Attempt {attempt}/{cfg.MAX_ATTEMPTS} — {stance.pragmatic_role}")

        # Stage 1: generate — inject feedback into role_hint for retry attempts
        augmented = StanceConfig(
            slur           = stance.slur,
            speaker        = stance.speaker,
            pragmatic_role = stance.pragmatic_role,
            community      = stance.community,
            language       = stance.language,
            role_hint      = (stance.role_hint + "\n\n" + feedback).strip()
                             if feedback else stance.role_hint,
        )
        text = generate_candidate(augmented)

        if not text:
            log.warning("  Stage 1: empty output — regenerating")
            feedback = (
                f"Previous attempt produced no usable output. "
                f"Generate a complete Twitter post containing {stance.slur!r}."
            )
            continue

        log.debug(f"  Generated: {text[:120]!r}")

        # Stage 2: instruct validation
        instruct_reason  = ""
        instruct_verdict = None
        if not cfg.SKIP_INSTRUCT:
            instruct_verdict = validate(text, stance)
            log.info(
                f"  Stage 2: {'✓' if instruct_verdict.accepted else '✗'} "
                f"[{instruct_verdict.confidence}] {instruct_verdict.reasoning}"
            )
            if not instruct_verdict.accepted:
                instruct_reason = instruct_verdict.reasoning

        # Stage 3: MSEC gate (primary) + I_rec (recorded for comparison)
        msec_bd, irec_bd = compute_msec(text, stance.slur)
        passes = _msec_passes(msec_bd, stance.pragmatic_role)

        log.info(
            f"  Stage 3 MSEC={msec_bd.composite:.3f} "
            f"(S={msec_bd.S_norm:.3f} P={msec_bd.P:.3f} "
            f"R={msec_bd.R_self:.3f} E={msec_bd.E_norm:.3f}) "
            f"{'✓' if passes else '✗'} | "
            f"I_rec={irec_bd.composite:.3f}"
        )

        instruct_ok = cfg.SKIP_INSTRUCT or (
            instruct_verdict is not None and instruct_verdict.accepted
        )
        accepted = instruct_ok and passes

        if accepted:
            log.info(f"  ✓ Accepted on attempt {attempt}")
            return GeneratedExample(
                text             = text,
                stance           = stance,
                irec             = irec_bd,
                msec             = msec_bd,
                instruct_verdict = instruct_verdict,
                accepted         = True,
                attempts         = attempt,
                regen_feedback   = feedback,
            )

        # Stage 4: feedback for next attempt (from MSEC breakdown)
        feedback = build_feedback(msec_bd, stance, instruct_reason)
        log.info(f"  Stage 4 feedback:\n{feedback}")

    log.warning(
        f"  ✗ Exhausted {cfg.MAX_ATTEMPTS} attempts — discarding."
    )
    return None
