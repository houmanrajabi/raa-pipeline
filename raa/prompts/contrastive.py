"""
raa/prompts/contrastive.py

Builds the generation prompt for the non-reclaimed counterpart (Stage 2b).

The counterpart is anchored on the accepted reclaimed example to preserve
surface form while switching pragmatic stance. This is the core of the
contrastive pairing guarantee (Slide 10): pairs vary ONLY in pragmatic
stance, not in vocabulary.

Memory design: single-turn with anchor in user message.
    The pair relationship is a one-shot instruction, not a conversation.
    Multi-turn history would accumulate across pairs, risking cross-pair
    vocabulary contamination where words from pair N leak into pair N+1.

Returns (system_prompt, user_prompt) — same interface as generation.py.
"""

from raa.data.schemas import StanceConfig
from raa.prompts.generation import SYSTEM_PROMPT

# ── Role hints for non-reclaimed counterparts ─────────────────────────────────
# Rotated by pipeline/pair.py across the three Label-0 sub-types to prevent
# clustering in a single register (Slide 10 Q&A).

NON_RECLAIMING_HINTS = [
    "use the slur to attack or demean the target directly",
    "reference or quote the slur in a neutral, descriptive way without performing either stance",
    "report being targeted by the slur as a victim — first-person patient, not agent",
]


def build_contrastive_prompt(
    nr_cfg:      StanceConfig,
    anchor_text: str,
) -> tuple[str, str]:
    """
    Returns (system_prompt, user_prompt) for the non-reclaimed counterpart.

    Parameters
    ----------
    nr_cfg      : StanceConfig for the counterpart (pragmatic_role="non_reclaiming")
    anchor_text : the accepted reclaimed example — shown to the model as anchor
    """
    role_hint = nr_cfg.role_hint or NON_RECLAIMING_HINTS[0]

    user_prompt = (
        f"ANCHOR — ACCEPTED RECLAIMED EXAMPLE\n"
        f"────────────────────────────────────\n"
        f"{anchor_text}\n\n"
        f"COUNTERPART SPECIFICATION\n"
        f"─────────────────────────\n"
        f"Slur token       : {nr_cfg.slur!r}  ← must appear in the counterpart\n"
        f"Speaker          : "
        f"{'a self-identified member' if nr_cfg.speaker == 'insider' else 'a person external'}"
        f" of the {nr_cfg.community} community\n"
        f"Pragmatic role   : NOT RECLAIMING — {role_hint}\n\n"
        f"MIRRORING CONSTRAINTS\n"
        f"─────────────────────\n"
        f"1. Use the same slur token ({nr_cfg.slur!r}) — do not substitute or omit it\n"
        f"2. Match the approximate length of the anchor (≤ 280 characters)\n"
        f"3. Echo the syntactic context around the slur where natural\n"
        f"4. Change ONLY the pragmatic stance — who is doing what to whom\n"
        f"5. Do NOT copy the anchor verbatim\n\n"
        f"Generate one Twitter counterpart post that performs the specified "
        f"pragmatic role while mirroring the surface form of the anchor."
    )

    return SYSTEM_PROMPT, user_prompt
