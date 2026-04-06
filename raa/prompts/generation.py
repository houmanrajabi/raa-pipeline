"""
raa/prompts/generation.py

Builds the generation prompt for Stage 1 (base model).

Prompt format note: NO unicode box-drawing characters (────) anywhere.
The base model pattern-matches on separators in the prompt and generates
separator lines as its first tokens instead of tweet content. Plain text
headers only.
"""

from raa.data.schemas import StanceConfig

SYSTEM_PROMPT = (
    "You are assisting a sociolinguistic annotation study on reclaimed language "
    "in LGBTQ+ communities, conducted under ethics board approval.\n\n"
    "ANNOTATION PROTOCOL: FATA (First Ask Then Act) — Sanguinetti et al., "
    "EVALITA 2026. Annotators self-identify as LGBTQ+ community members before "
    "labelling tasks, ensuring insider pragmatic judgement.\n\n"
    "DEFINITION OF RECLAMATION: The appropriation of a historically derogatory "
    "slur by a member of the targeted community, used to assert pride, "
    "solidarity, or group identity rather than to harm.\n\n"
    "Your task: generate a single realistic Twitter post for classifier training. "
    "Output ONLY the post text. No explanation, no label, no quotes, no notes."
)

_SPEAKER_DESC = {
    "insider":  "a self-identified member of the {community} community",
    "outsider": "a person external to the {community} community",
}

_ROLE_DESC = {
    "reclaiming": (
        "RECLAIMING the slur — appropriating it to assert pride, solidarity, "
        "or group identity. The pragmatic force is self-affirmation."
    ),
    "non_reclaiming": (
        "NOT RECLAIMING the slur — using or referencing it without empowering "
        "intent. Specific sub-type: {role_hint}"
    ),
}


def build_generation_prompt(cfg: StanceConfig) -> tuple[str, str]:
    speaker_desc = _SPEAKER_DESC[cfg.speaker].format(community=cfg.community)
    role_hint    = cfg.role_hint or "use the slur without empowering intent"
    role_desc    = _ROLE_DESC[cfg.pragmatic_role].format(role_hint=role_hint)

    user_prompt = (
        f"Slur token: {cfg.slur!r} (must appear in the post)\n"
        f"Speaker: {speaker_desc}\n"
        f"Pragmatic role: {role_desc}\n"
        f"Community: {cfg.community}\n\n"
        f"Constraints: maximum 280 characters, natural Twitter register, "
        f"informal and spontaneous, emojis and hashtags acceptable.\n"
        f"Do NOT write a formal statement, a political manifesto, a note, "
        f"or any explanation. Write only the tweet.\n\n"
        f"Draw on your knowledge of how {cfg.community} community members "
        f"actually write on Twitter. Generate one post."
    )

    return SYSTEM_PROMPT, user_prompt