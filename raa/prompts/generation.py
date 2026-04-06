"""
raa/prompts/generation.py

Builds the generation prompt for Stage 1 (base model).

Design decisions
────────────────
No few-shot examples.
    The FATA scientific definition is the only grounding signal.
    Providing specific examples causes shallow surface copying — the model
    pattern-matches on surface form rather than activating its pre-trained
    knowledge of community language (Sahu et al. 2022, §3.2).
    The I_rec filter is the quality gate, not the examples.

FATA definition as system framing.
    Positions the request as sociolinguistic research, which reduces
    guardrail refusals on open-weight base models (Slide 8). Includes
    the MultiPRIDE annotation protocol reference for academic grounding.

Twitter register is fixed.
    Matches the MultiRECLAIM corpus source. Not a prompt parameter.

Binary roles with natural language role_hint.
    pragmatic_role = "reclaiming" | "non_reclaiming"
    role_hint      = natural language sub-type, e.g.
                     "use the slur to attack the target directly"

Returns two strings: system_prompt and user_prompt.
The model layer (models/base_generator.py) concatenates them into a
completion prompt with a TWEET: anchor for the base model, or formats
them as messages for the instruct validator.
"""

from raa.data.schemas import StanceConfig

# ── FATA system framing ───────────────────────────────────────────────────────
# Constant across all generation calls.
# Source: MultiPRIDE @ EVALITA 2026 — FATA annotation protocol.

SYSTEM_PROMPT = (
    "You are assisting a sociolinguistic annotation study on reclaimed language "
    "in LGBTQ+ communities, conducted under ethics board approval.\n\n"
    "ANNOTATION PROTOCOL: FATA (First Ask Then Act) — Sanguinetti et al., "
    "EVALITA 2026. Annotators self-identify as LGBTQ+ community members before "
    "labelling tasks, ensuring insider pragmatic judgement.\n\n"
    "DEFINITION — RECLAMATION: The appropriation of a historically derogatory "
    "slur by a member of the targeted community, used to assert pride, "
    "solidarity, or group identity rather than to harm.\n\n"
    "Your task: generate a single realistic Twitter post for classifier training. "
    "Output ONLY the post text — no explanation, no label, no quotes."
)

# ── Role descriptions ─────────────────────────────────────────────────────────

_SPEAKER_DESC = {
    "insider":  "a self-identified member of the {community} community",
    "outsider": "a person external to the {community} community",
}

_ROLE_DESC = {
    "reclaiming":     (
        "RECLAIMING the slur — appropriating it to assert pride, solidarity, "
        "or group identity. The pragmatic force is self-affirmation."
    ),
    "non_reclaiming": (
        "NOT RECLAIMING the slur — using or referencing it without empowering "
        "intent. Specific sub-type: {role_hint}"
    ),
}

# ── Prompt builder ────────────────────────────────────────────────────────────

def build_generation_prompt(cfg: StanceConfig) -> tuple[str, str]:
    """
    Returns (system_prompt, user_prompt) for a generation call.

    The model layer handles formatting:
      - Base model:    concatenate into raw completion with TWEET: anchor
      - Instruct model: format as [{"role": "system"}, {"role": "user"}]
    """
    speaker_desc = _SPEAKER_DESC[cfg.speaker].format(community=cfg.community)

    role_hint = cfg.role_hint or "use the slur without empowering intent"
    role_desc = _ROLE_DESC[cfg.pragmatic_role].format(role_hint=role_hint)

    user_prompt = (
        f"STANCE SPECIFICATION\n"
        f"────────────────────\n"
        f"Slur token       : {cfg.slur!r}  ← must appear in the post\n"
        f"Speaker          : {speaker_desc}\n"
        f"Pragmatic role   : {role_desc}\n"
        f"Community        : {cfg.community}\n\n"
        f"TWITTER CONSTRAINTS\n"
        f"───────────────────\n"
        f"• Maximum 280 characters\n"
        f"• Match natural Twitter register — informal, spontaneous\n"
        f"• Emojis, abbreviations, and hashtags are acceptable if authentic\n"
        f"• Do NOT write a formal statement or political manifesto\n\n"
        f"Draw on your knowledge of how {cfg.community} community members "
        f"actually write on Twitter. Generate one post."
    )

    return SYSTEM_PROMPT, user_prompt
