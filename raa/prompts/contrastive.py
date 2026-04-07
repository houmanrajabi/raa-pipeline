"""
raa/prompts/contrastive.py

Builds document-continuation prompts for counterpart generation (Stage 2b).
Same paradigm as generation.py — no [SYSTEM]/[USER] blocks.
"""

from raa.data.schemas import StanceConfig
from raa.prompts.generation import _CORPUS_HEADER, TWEET_ANCHOR

NON_RECLAIMING_HINTS = [
    "an outsider using the slur to attack or demean the target directly",
    "a speaker referencing the slur in a neutral, descriptive way without performing either stance",
    "an insider reporting being targeted by the slur as a victim — first-person patient, not agent",
]


def build_contrastive_prompt(
    nr_cfg:      StanceConfig,
    anchor_text: str,
) -> str:
    """
    Returns a document-continuation prompt for the non-reclaimed counterpart.
    Shows the accepted reclaimed post as Example N, then opens Example N+1.
    """
    role_hint = nr_cfg.role_hint or NON_RECLAIMING_HINTS[0]

    prompt = (
        f"{_CORPUS_HEADER}"
        f"Example 1: A spontaneous, informal Twitter post demonstrating "
        f"reclamation of the slur {nr_cfg.slur!r} — an insider asserting pride.\n"
        f'Post text: "{anchor_text}"\n\n'
        f"Example 2: A contrasting post using the same slur {nr_cfg.slur!r} "
        f"but demonstrating a different pragmatic role — {role_hint}.\n"
        f'Post text: "'
    )

    return prompt