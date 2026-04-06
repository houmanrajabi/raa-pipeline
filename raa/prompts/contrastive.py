"""
raa/prompts/contrastive.py

Builds the generation prompt for the non-reclaimed counterpart (Stage 2b).
No unicode separator characters — see generation.py for rationale.
"""

from raa.data.schemas import StanceConfig
from raa.prompts.generation import SYSTEM_PROMPT

NON_RECLAIMING_HINTS = [
    "use the slur to attack or demean the target directly",
    "reference or quote the slur in a neutral, descriptive way without performing either stance",
    "report being targeted by the slur as a victim — first-person patient, not agent",
]


def build_contrastive_prompt(
    nr_cfg:      StanceConfig,
    anchor_text: str,
) -> tuple[str, str]:
    role_hint = nr_cfg.role_hint or NON_RECLAIMING_HINTS[0]

    user_prompt = (
        f"Anchor example (accepted reclaimed post):\n"
        f"{anchor_text}\n\n"
        f"Generate a counterpart post that uses the same slur ({nr_cfg.slur!r}) "
        f"but performs a DIFFERENT pragmatic role: {role_hint}.\n\n"
        f"Rules:\n"
        f"1. The slur {nr_cfg.slur!r} must appear in the counterpart.\n"
        f"2. Maximum 280 characters, natural Twitter register.\n"
        f"3. Echo the syntactic context around the slur where natural.\n"
        f"4. Change ONLY the pragmatic stance — who is doing what to whom.\n"
        f"5. Do NOT copy the anchor verbatim.\n"
        f"6. Output ONLY the tweet text. No explanation, no notes, no label.\n\n"
        f"Generate one counterpart post now."
    )

    return SYSTEM_PROMPT, user_prompt