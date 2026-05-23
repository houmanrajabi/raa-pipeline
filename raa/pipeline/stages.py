"""
raa/pipeline/stages.py

Stages 1-4 for one StanceConfig (reclaimed side only).
Counterpart generation is handled in pair.py.
"""

import logging
from raa import config as cfg
from raa.data.schemas import StanceConfig, GeneratedExample
from raa.models.base_generator import generate_candidate
from raa.models.instruct_validator import validate
from raa.scoring.msec import compute_msec

log = logging.getLogger("raa")


def _msec_passes(msec_bd, role: str) -> bool:
    return msec_bd.composite >= cfg.IREC_THRESHOLD


def build_feedback(msec_bd, stance: StanceConfig, instruct_reason: str = "") -> str:
    lines = []
    idx   = 1

    if instruct_reason:
        lines.append(
            f"[{idx}] PRAGMATIC ROLE MISMATCH — validator rejected: {instruct_reason}."
            f" The post must clearly perform RECLAIMING."
        )
        idx += 1

    if msec_bd.P < 0.15:
        lines.append(
            f"[{idx}] SENTIMENT DEFICIT — the context around {stance.slur!r} reads as "
            f"negative or neutral. Surround the slur with clearly positive language: "
            f"pride, affirmation, solidarity, joy."
        )
        idx += 1

    if msec_bd.R_self < 0.2:
        lines.append(
            f"[{idx}] SELF-REFERENCE DEFICIT — reclamation is typically a first-person "
            f"or second-person address. Include pronouns (I, me, my, we, us, our, you) "
            f"to perform identity ownership rather than third-person description. "
            f"Note: second-person reclamation ('You [slur]s are icons') is also valid."
        )
        idx += 1

    if msec_bd.E_norm < 0.1:
        lines.append(
            f"[{idx}] EMPOWERMENT DEFICIT — include at least one community-affirmative "
            f"term (pride, lgbt, queer, community, proud, etc.)."
        )
        idx += 1

    return "\n".join(lines) if lines else "General quality improvement needed."


def run_stages(stance: StanceConfig) -> GeneratedExample | None:
    """
    Runs Stages 1-4 for one StanceConfig.

    Returns an accepted GeneratedExample or None if all attempts exhausted.
    Both MSEC and I_rec breakdowns are stored in the returned example.

    Sequential loading (SEQUENTIAL_LOADING=True):
        Each iteration: [reload base] -> Stage 1 -> [unload base] -> Stage 2
        -> Stage 3 -> Stage 4. Base model is only resident during generation,
        freeing VRAM for the instruct model during validation.
    """
    feedback = ""

    for attempt in range(1, cfg.MAX_ATTEMPTS + 1):
        log.info(f"  Attempt {attempt}/{cfg.MAX_ATTEMPTS} — {stance.pragmatic_role}")

        # Reload base model at top of loop (sequential mode only).
        # Base model is needed only for Stage 1 — reload here, unload after.
        if cfg.SEQUENTIAL_LOADING:
            from raa.models.base_generator import reload as reload_base
            reload_base()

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

        # Unload base model immediately after generation (sequential mode only).
        # Frees ~16GB VRAM before loading instruct model for Stage 2.
        if cfg.SEQUENTIAL_LOADING:
            from raa.models.base_generator import unload as unload_base
            unload_base()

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

        # Unload instruct model after validation (sequential mode only).
        # Without this, next iteration reloads base while instruct stays resident:
        # base(16GB) + instruct(16GB) = 32GB → OOM on 24GB GPU.
        if cfg.SEQUENTIAL_LOADING and not cfg.SKIP_INSTRUCT:
            from raa.models.instruct_validator import unload as unload_instruct
            unload_instruct()

        # Stage 3: MSEC gate (primary) + I_rec (recorded for comparison).
        # Scoring models are CPU-resident — no VRAM competition with instruct.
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