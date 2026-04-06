"""
raa/pipeline/stages.py

Stages 1–4 of the RAA pipeline for a single StanceConfig.

Stage 1  generate_candidate()    Base model generates a candidate post
Stage 2  validate_candidate()    Instruct model checks pragmatic authenticity
Stage 3  score_candidate()       I_rec filter — pragmatic quality gate
Stage 4  build_feedback()        Targeted regeneration feedback from breakdown

run_stages() orchestrates 1–4 with the retry loop and returns an accepted
GeneratedExample or None if all attempts are exhausted.
"""

import logging
from raa import config as cfg
from raa.data.schemas import GeneratedExample, IrecBreakdown, StanceConfig, LABEL_1_ROLES
from raa.models.base_generator import generate_candidate
from raa.models.instruct_validator import validate
from raa.scoring.irec import compute_irec

log = logging.getLogger("raa")


# ── Stage 3: I_rec gate ───────────────────────────────────────────────────────

def _irec_passes(bd: IrecBreakdown, role: str) -> bool:
    """
    Label-1 (reclaiming)    : composite >= IREC_THRESHOLD
    Label-0 (non_reclaiming): composite <  IREC_THRESHOLD
                              (high score = drift into reclamation territory)
    """
    if role in LABEL_1_ROLES:
        return bd.composite >= cfg.IREC_THRESHOLD
    return bd.composite < cfg.IREC_THRESHOLD


# ── Stage 4: regeneration feedback ───────────────────────────────────────────

def build_feedback(
    bd:              IrecBreakdown,
    stance:          StanceConfig,
    instruct_reason: str = "",
) -> str:
    """
    Translates low I_rec components and Instruct rejection into targeted
    natural-language hints for the next generation attempt.
    Each hint addresses one specific deficit rather than repeating the full prompt.
    """
    hints = []

    if stance.pragmatic_role in LABEL_1_ROLES:
        if bd.P < 0.05:
            hints.append(
                f"SENTIMENT DEFICIT — {stance.slur!r} must appear alongside "
                f"clearly positive language (pride, affirmation, solidarity). "
                f"The surrounding text reads as negative or neutral."
            )
        if bd.R_self < 0.3:
            hints.append(
                "SELF-REFERENCE DEFICIT — insider reclamation is a first-person "
                "act. Include pronouns like I, me, my, we, us, our to perform "
                "identity ownership, not third-person description."
            )
        if bd.E_norm < 0.1:
            hints.append(
                "EMPOWERMENT DEFICIT — include at least one community-affirmative "
                "term (pride, lgbt, queer, community, proud, etc.) to signal "
                "reclamatory intent."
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

    Returns an accepted GeneratedExample, or None if all attempts exhausted.
    Feedback from each failed attempt is appended to the StanceConfig's
    role_hint for the next attempt so the model gets increasingly specific
    guidance without repeating the full prompt.
    """
    feedback       = ""
    last_text      = ""
    last_bd: IrecBreakdown | None = None

    for attempt in range(1, cfg.MAX_ATTEMPTS + 1):
        log.info(f"  Attempt {attempt}/{cfg.MAX_ATTEMPTS} — {stance.pragmatic_role}")

        # Stage 1: generate
        # Inject feedback into role_hint for subsequent attempts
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
        last_text = text

        # Stage 2: instruct validation (skip if configured)
        instruct_reason = ""
        instruct_verdict = None
        if not cfg.SKIP_INSTRUCT:
            instruct_verdict = validate(text, stance)
            log.info(
                f"  Stage 2: {'✓' if instruct_verdict.accepted else '✗'} "
                f"[{instruct_verdict.confidence}] {instruct_verdict.reasoning}"
            )
            if not instruct_verdict.accepted:
                instruct_reason = instruct_verdict.reasoning

        # Stage 3: I_rec filter
        bd = compute_irec(text)
        last_bd = bd
        passes  = _irec_passes(bd, stance.pragmatic_role)
        log.info(
            f"  Stage 3: I_rec={bd.composite:.3f} "
            f"(P={bd.P:.3f} R={bd.R_self:.3f} E={bd.E_norm:.3f}) "
            f"{'✓' if passes else '✗'}"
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
                irec             = bd,
                instruct_verdict = instruct_verdict,
                accepted         = True,
                attempts         = attempt,
                regen_feedback   = feedback,
            )

        # Stage 4: build feedback for next attempt
        feedback = build_feedback(bd, stance, instruct_reason)
        log.info(f"  Stage 4 feedback:\n{feedback}")

    log.warning(
        f"  ✗ Exhausted {cfg.MAX_ATTEMPTS} attempts — discarding. "
        f"Last I_rec={last_bd.composite:.3f if last_bd else 'N/A'}"
    )
    return None
