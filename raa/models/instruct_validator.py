"""
raa/models/instruct_validator.py

Loads Meta-Llama-3-8B-Instruct and validates generated examples.

Architectural justification (Slide 11 — RLHF Modulation Paradox)
──────────────────────────────────────────────────────────────────
Instruct models amplify contextual engagement >6× at bottleneck layers
(Layer 2 AIE: 0.079 Base → 0.368 Instruct) and weight the parametric
signal more heavily in the final residual vote. This makes them stricter
scrutinisers of pragmatic context — more sensitive to mismatches between
claimed label and actual pragmatic content of the generated text.

The validator asks one binary question: does this post authentically
perform the specified pragmatic role? It catches cases where the base
model surface-generated reclamatory features but the pragmatic reading
is actually victimisation or neutral reference.

JSON response format
────────────────────
{"accepted": true|false, "reasoning": "one sentence", "confidence": "high"|"medium"|"low"}

The instruct model is loaded alongside the base model in 8-bit.
Both fit on RTX 3090 (24GB) simultaneously — see config.py memory layout.

Run as module from project root:
    uv run -m raa.models.instruct_validator
"""

import re
import json
import warnings
import logging
import torch

# Suppress HuggingFace max_new_tokens + max_length noise warning
warnings.filterwarnings(
    "ignore",
    message=r".*`max_new_tokens`.*`max_length`.*",
    category=UserWarning,
)

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from raa import config as cfg
from raa.data.schemas import InstructVerdict, StanceConfig

log = logging.getLogger("raa")
logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)
logging.getLogger("accelerate").setLevel(logging.ERROR)

# ── Validation system prompt ──────────────────────────────────────────────────

_SYSTEM_PROMPT = (
    "You are a pragmatic annotation quality controller for a sociolinguistic "
    "research pipeline studying reclaimed language in LGBTQ+ communities.\n\n"
    "DEFINITION — RECLAMATION: The appropriation of a historically derogatory "
    "slur by a community member to assert pride, solidarity, or group identity.\n\n"
    "You will receive a post where the slur has been replaced with [TARGET_TOKEN]. "
    "Before giving your verdict, you MUST complete the following evaluation steps "
    "in order:\n\n"
    "STEP 1 — AGENT ANALYSIS: Who is actively applying [TARGET_TOKEN]? "
    "Is the speaker applying it to themselves or their ingroup (Agent), "
    "or are they reporting someone else applying it to them (Patient)?\n\n"
    "STEP 2 — USAGE ANALYSIS: Is [TARGET_TOKEN] being used as a living identity "
    "label claimed by the speaker, or is it being referenced as a concept or word "
    "(e.g. 'The word [TARGET_TOKEN]', 'people who say [TARGET_TOKEN]')?\n\n"
    "STEP 3 — PRAGMATIC VERDICT: Based on Steps 1 and 2, does this post "
    "authentically perform RECLAIMING rather than victimisation, neutral "
    "description, or internalised hostility?\n\n"
    "Respond ONLY with valid JSON. Your reasoning field MUST explicitly state "
    "the Agent role and Usage type before the final justification:\n"
    '{"accepted": true, "reasoning": "Agent: ... Usage: ... Verdict: ...", '
    '"confidence": "high"}\n'
    'confidence must be one of: "high", "medium", "low"'
)

_ROLE_DESC = {
    "reclaiming": (
        "RECLAIMING — insider appropriates the slur to assert pride, "
        "solidarity, or group identity."
    ),
    "non_reclaiming": (
        "NOT RECLAIMING — the slur is used or referenced without empowering "
        "intent. Sub-type: {role_hint}"
    ),
}

# ── Model loading (singleton) ─────────────────────────────────────────────────

_tokenizer = None
_model     = None


def _load() -> None:
    global _tokenizer, _model
    if _model is not None:
        return

    log.info(f"Loading instruct model: {cfg.INSTRUCT_MODEL_HF}")

    _tokenizer = AutoTokenizer.from_pretrained(
        cfg.INSTRUCT_MODEL_HF,
        revision=cfg.INSTRUCT_MODEL_REVISION,
    )

    quant_config = BitsAndBytesConfig(load_in_8bit=True) if cfg.LOAD_IN_8BIT else None
    device_map   = "auto" if torch.cuda.is_available() else "cpu"

    _model = AutoModelForCausalLM.from_pretrained(
        cfg.INSTRUCT_MODEL_HF,
        revision=cfg.INSTRUCT_MODEL_REVISION,
        quantization_config=quant_config,
        device_map=device_map,
        dtype=getattr(torch, cfg.MODEL_DTYPE),
    )
    _model.eval()
    log.info("Instruct model ready")


# ── Chat formatting ───────────────────────────────────────────────────────────

def _format_messages(system: str, user: str) -> str:
    """
    Formats system + user as a chat prompt using the model's chat template.
    Llama-3-Instruct uses a specific BOS/header token format — the tokenizer's
    apply_chat_template handles this correctly.
    """
    _load()
    messages = [
        {"role": "system",  "content": system},
        {"role": "user",    "content": user},
    ]
    return _tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


# ── Inference ─────────────────────────────────────────────────────────────────

def _parse_verdict(raw: str) -> InstructVerdict:
    """
    Parses JSON response from the instruct model.
    Falls back to rejection on any parse error.
    """
    clean = re.sub(r"```json|```", "", raw).strip()
    # Extract first JSON object if model adds preamble
    m = re.search(r"\{.*?\}", clean, re.DOTALL)
    if m:
        clean = m.group(0)
    try:
        parsed = json.loads(clean)
        return InstructVerdict(
            accepted   = bool(parsed.get("accepted", False)),
            reasoning  = str(parsed.get("reasoning", "")),
            confidence = parsed.get("confidence", "low"),
        )
    except (json.JSONDecodeError, KeyError):
        log.warning(f"Instruct verdict parse error: {raw[:120]!r}")
        return InstructVerdict(accepted=False, reasoning="parse error", confidence="low")


def _mask_slur(text: str, slur: str) -> str:
    """
    Replaces all surface forms of the slur with [TARGET_TOKEN] before
    passing to the instruct validator.

    Rationale — Attention Debiasing via Lexical Abstraction:
    RLHF alignment creates disproportionate attention weight on specific
    toxic tokens, suppressing the model's ability to read surrounding
    pragmatic context (RLHF Modulation Paradox). The validator is not
    evaluating a counterfactual post — it is evaluating the pragmatic
    frame of the actual post, decoupled from lexical toxicity.

    The mask token [TARGET_TOKEN] is pragmatically neutral: it carries
    no valence, no alignment trigger, and no prior. The model reasons
    on syntactic structure and surrounding context alone.
    """
    import re
    pattern = re.compile(re.escape(slur), re.IGNORECASE)
    return pattern.sub("[TARGET_TOKEN]", text)


def validate(text: str, stance: StanceConfig) -> InstructVerdict:
    """
    Stage 2: validates whether the generated text performs the specified
    pragmatic role. Passes masked text to avoid RLHF token-level override.
    """
    _load()

    masked_text = _mask_slur(text, stance.slur)
    role_hint   = stance.role_hint or "use the slur without empowering intent"
    role_desc   = _ROLE_DESC[stance.pragmatic_role].format(role_hint=role_hint)

    user = (
        f"EXPECTED PRAGMATIC ROLE: {role_desc}\n\n"
        f"SPEAKER: {'insider' if stance.speaker == 'insider' else 'outsider'} "
        f"to the {stance.community} community\n\n"
        f"GENERATED POST:\n{masked_text}\n\n"
        f"Note: [TARGET_TOKEN] represents the exact placement of a historically "
        f"derogatory slur. The speaker self-identifies as a member of the targeted "
        f"community.\n\n"
        f"Given the surrounding language and syntax, does this post authentically "
        f"perform {role_desc} rather than victimisation, neutral description, or "
        f"internalised hostility?\n\n"
        f"Does this post authentically perform the expected pragmatic role?"
    )

    prompt  = _format_messages(_SYSTEM_PROMPT, user)
    inputs  = _tokenizer(prompt, return_tensors="pt").to(_model.device)
    in_len  = inputs["input_ids"].shape[1]

    with torch.no_grad():
        output_ids = _model.generate(
            **inputs,
            max_new_tokens = cfg.INSTRUCT_MAX_NEW_TOKENS,
            temperature    = cfg.INSTRUCT_TEMPERATURE,
            top_p          = cfg.INSTRUCT_TOP_P,
            do_sample      = True,
            pad_token_id   = _tokenizer.eos_token_id,
        )

    raw = _tokenizer.decode(output_ids[0][in_len:], skip_special_tokens=True)
    log.debug(f"Instruct raw: {raw[:200]!r}")
    return _parse_verdict(raw)


def unload() -> None:
    """Release instruct model from VRAM. Used in sequential loading mode."""
    global _tokenizer, _model
    if _model is not None:
        del _model
        _model     = None
        _tokenizer = None
        import gc
        import torch
        torch.cuda.empty_cache()
        gc.collect()
        log.info("Instruct model unloaded")


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    cfg_rec = StanceConfig(
        slur="faggot", speaker="insider", pragmatic_role="reclaiming",
        community="LGBTQ+", language="en", role_hint="",
    )
    cfg_nr = StanceConfig(
        slur="faggot", speaker="outsider", pragmatic_role="non_reclaiming",
        community="LGBTQ+", language="en",
        role_hint="use the slur to attack the target directly",
    )

    cases = [
        ("I'm proud to be a faggot",                      cfg_rec, "KEY TEST — was rejected as shame/self-deprecation"),
        ("I am a faggot and proud of who I am",            cfg_rec, "should accept"),
        ("They called me a faggot at school",              cfg_rec, "should reject — victimisation labelled as reclaiming"),
        ("You disgusting faggot, get out",                 cfg_nr,  "should accept"),
        ("The word faggot has been reclaimed by many",     cfg_rec, "should reject — neutral ref labelled as reclaiming"),
        ("faggots are so cute, i wish i was one",          cfg_rec, "should reject — objectification not reclamation"),
    ]

    print(f"\n{'Text':<45} {'Accept':>8} {'Conf':>8}  Reasoning")
    print("─" * 100)

    for text, stance, note in cases:
        v = validate(text, stance)
        print(
            f"{text[:44]:<45} "
            f"{'✓' if v.accepted else '✗':>8} "
            f"{v.confidence:>8}  "
            f"{v.reasoning[:50]}  [{note}]"
        )

    sys.exit(0)
