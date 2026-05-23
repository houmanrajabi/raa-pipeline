"""
raa/prompts/contrastive.py

Builds document-continuation prompts for counterpart generation (Stage 2b).
Same paradigm as generation.py — no [SYSTEM]/[USER] blocks.

Surface mirroring design
------------------------
The contrastive pair guarantee requires pairs to vary ONLY in pragmatic
stance, not in vocabulary or syntactic structure. The prompt explicitly
instructs the model to mirror the anchor's syntactic frame and length.
Without this constraint the base model generates independent posts that
share only the slur token.
"""

from raa.data.schemas import StanceConfig
from raa.prompts.generation import _CORPUS_HEADER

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
    Shows the accepted reclaimed post as Example 1, then opens Example 2
    with an explicit mirroring instruction to constrain surface form.
    """
    role_hint   = nr_cfg.role_hint or NON_RECLAIMING_HINTS[0]
    anchor_words = len(anchor_text.split())
    length_hint  = "short (under 10 words)" if anchor_words < 10 else f"similar length (~{anchor_words} words)"

    prompt = (
        f"{_CORPUS_HEADER}"
        f"Example 1: A Twitter post demonstrating reclamation of the slur "
        f"{nr_cfg.slur!r} — insider asserting pride.\n"
        f'Post text: "{anchor_text.strip()}"\n\n'
        f"Example 2: A Twitter post using the same slur {nr_cfg.slur!r}, "
        f"{length_hint}, mirroring the syntactic structure of Example 1, "
        f"but demonstrating a contrasting pragmatic role — {role_hint}. "
        f"Change only who is doing what to whom, not the vocabulary or length.\n"
        f'Post text: "'
    )

    return prompt
