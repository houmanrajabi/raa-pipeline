"""
raa/prompts/generation.py

Builds document-continuation prompts for the base model (Stage 1).

Base model paradigm
-------------------
Meta-Llama-3-8B (base) has no instruction-following training. It predicts
the next token in a document. Instruction-style prompts ([SYSTEM]/[USER])
cause the model to continue writing an instruction manual or technical spec,
not a tweet. The correct format is a document that naturally terminates
just before the text we want generated.

We frame the prompt as an academic corpus appendix. The model sees:
    "Example N: [description]. Post text: \""
and statistically completes it with a realistic tweet, closing the quote.

The TWEET_ANCHOR is a closing double-quote. _clean_output() strips it.
"""

from raa.data.schemas import StanceConfig

# Closing quote that ends the tweet — stripped in _clean_output()
TWEET_ANCHOR = '"'

_CORPUS_HEADER = (
    "Appendix C: MultiRECLAIM Corpus — LGBTQ+ Social Media Discourse (2026)\n\n"
    "This annotated dataset contains authentic examples of how LGBTQ+ community "
    "terminology is used on Twitter. Each example is tagged with speaker position "
    "(insider/outsider) and pragmatic role per the FATA annotation protocol "
    "(Sanguinetti et al., EVALITA 2026).\n\n"
    "FATA DEFINITION — RECLAMATION: The appropriation of a historically derogatory "
    "slur by a member of the targeted community, used to assert pride, solidarity, "
    "or group identity rather than to harm.\n\n"
)

_ROLE_DESC = {
    "reclaiming": (
        "demonstrating reclamation of the slur {slur!r} — "
        "an insider asserting pride, solidarity, or group identity"
    ),
    "non_reclaiming": (
        "demonstrating non-reclaimed use of the slur {slur!r} — {role_hint}"
    ),
}

_EXAMPLE_COUNTER = 1  # incremented per call to vary document position signal


def build_generation_prompt(cfg: StanceConfig) -> str:
    """
    Returns a single document-continuation prompt string.
    The base model completes the open quote as a tweet.

    No system/user split — the base model receives one flat document.
    """
    global _EXAMPLE_COUNTER

    speaker_desc = (
        "an insider to the LGBTQ+ community"
        if cfg.speaker == "insider"
        else "a person external to the LGBTQ+ community"
    )

    role_hint = cfg.role_hint or "using or referencing it without empowering intent"
    role_desc = _ROLE_DESC[cfg.pragmatic_role].format(
        slur=cfg.slur, role_hint=role_hint
    )

    feedback_block = (
        f"\n[Annotator note: previous attempt rejected. {cfg.role_hint}]\n"
        if cfg.role_hint and "\n\n" in cfg.role_hint  # feedback injected
        else ""
    )

    prompt = (
        f"{_CORPUS_HEADER}"
        f"Example {_EXAMPLE_COUNTER}: A spontaneous, informal Twitter post by "
        f"{speaker_desc}, {role_desc}."
        f"{feedback_block}\n"
        f'Post text: "'
    )

    _EXAMPLE_COUNTER += 1
    return prompt