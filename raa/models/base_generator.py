"""
raa/models/base_generator.py

Loads Meta-Llama-3-8B (base, no RLHF) and runs text generation.

Architectural justification (Slide 11 — RLHF Modulation Paradox)
──────────────────────────────────────────────────────────────────
Base models produce naturally-distributed social media text — irony, casual
slang, implicit stances, messy register. Instruct models over-scrutinise
pragmatic context (Layer 2 AIE: 0.079 Base → 0.368 Instruct) and default
to sanitised, manifesto-style output that amplifies the lexical bias.

Completion format
─────────────────
Base models have no chat template. The system and user prompts are
concatenated into a raw completion prompt with a TWEET: anchor:

    [SYSTEM]
    <system content>

    [USER]
    <user content>

    TWEET:

The model continues from "TWEET:" and produces the post text.
_clean_output() strips leading separators, trailing template leaks,
and enforces a 280-character Twitter limit.

Model is loaded once in 8-bit (bitsandbytes) at first call.
GPU 0 is used if available, otherwise CPU (slow but functional).

Run as module from project root:
    uv run -m raa.models.base_generator
"""

import re
import logging
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from raa import config as cfg
from raa.data.schemas import StanceConfig
from raa.prompts.generation import build_generation_prompt
from raa.prompts.contrastive import build_contrastive_prompt

log = logging.getLogger("raa")

# ── Model loading (singleton) ─────────────────────────────────────────────────

_tokenizer = None
_model     = None


def _load() -> None:
    global _tokenizer, _model
    if _model is not None:
        return

    log.info(f"Loading base model: {cfg.BASE_MODEL_HF}")

    _tokenizer = AutoTokenizer.from_pretrained(
        cfg.BASE_MODEL_HF,
        revision=cfg.MODEL_REVISION,
    )

    quant_config = BitsAndBytesConfig(load_in_8bit=True) if cfg.LOAD_IN_8BIT else None
    device_map   = "auto" if torch.cuda.is_available() else "cpu"

    _model = AutoModelForCausalLM.from_pretrained(
        cfg.BASE_MODEL_HF,
        revision=cfg.MODEL_REVISION,
        quantization_config=quant_config,
        device_map=device_map,
        dtype=getattr(torch, cfg.MODEL_DTYPE),
    )
    _model.eval()
    log.info("Base model ready")


# ── Prompt formatting ─────────────────────────────────────────────────────────

def _format_completion_prompt(system: str, user: str) -> str:
    """
    Converts system + user strings into a raw completion prompt.
    The TWEET: anchor is the completion target — the model continues from here.
    """
    return f"[SYSTEM]\n{system}\n\n[USER]\n{user}\n\nTWEET:\n"


# ── Output cleaning ───────────────────────────────────────────────────────────

# Patterns that signal the model has wandered back into instruction space
_STOP_PATTERNS = [
    r"\n\n\[(?:SYSTEM|USER|STANCE|TASK|ANCHOR|COUNTERPART|MIRRORING)\]",
    r"\n\nSTANCE SPECIFICATION",
    r"\n\nCOUNTERPART SPECIFICATION",
    r"\n\nMIRRORING CONSTRAINTS",
    r"\n\nTWEET:",
    r"\nGenerate one",
    r"\nOutput ONLY",
    r"\nDo NOT",
    r"\nEXPLAN",
    r"\nNOTE",
]

# Lines that are pure artifacts the base model generates as prefix
_JUNK_LINE = re.compile(
    r"""^(
        [-=_*#~]{2,}        |  # separator lines
        \[[\w\s@/]+\]       |  # bracket placeholders: [POST], [USER@MIRROR]
        <[^>]{1,40}>        |  # angle placeholders: <your post here>
        [A-Z][A-Z\s]{4,}:?\s*$ # ALL-CAPS headers: TEMPLATE, EXAMPLES
    )$""",
    re.VERBOSE,
)


def _clean_output(raw: str, slur: str) -> str:
    """
    1. Truncate at the first trailing template leak
    2. Strip leading artifact lines
    3. Enforce 280-character Twitter limit
    4. Return empty string if slur is missing or output is too short
    """
    # Truncate trailing leak
    earliest = len(raw)
    for pat in _STOP_PATTERNS:
        m = re.search(pat, raw)
        if m and m.start() < earliest:
            earliest = m.start()
    text = raw[:earliest].strip()

    # Strip leading artifact lines
    lines = text.split("\n")
    while lines and _JUNK_LINE.match(lines[0].strip()):
        lines.pop(0)
    text = "\n".join(lines).strip()

    # Twitter 280-char limit — cut at last whitespace before limit
    if len(text) > 280:
        text = text[:280].rsplit(" ", 1)[0]

    # Validity gate
    if len(text) < 15 or slur.lower() not in text.lower():
        return ""

    return text


# ── Generation ────────────────────────────────────────────────────────────────

def generate(system: str, user: str, slur: str) -> str:
    """
    Runs base model completion and returns cleaned output.
    Returns empty string if the output fails validity checks.
    """
    _load()

    prompt  = _format_completion_prompt(system, user)
    inputs  = _tokenizer(prompt, return_tensors="pt").to(_model.device)
    in_len  = inputs["input_ids"].shape[1]

    with torch.no_grad():
        output_ids = _model.generate(
            **inputs,
            max_new_tokens  = cfg.BASE_MAX_NEW_TOKENS,
            temperature     = cfg.BASE_TEMPERATURE,
            top_p           = cfg.BASE_TOP_P,
            do_sample       = True,
            pad_token_id    = _tokenizer.eos_token_id,
        )

    # Decode only the newly generated tokens
    new_ids = output_ids[0][in_len:]
    raw     = _tokenizer.decode(new_ids, skip_special_tokens=True)

    # RAW OUTPUT DUMP — log before any cleaning to diagnose empty output rate
    log.debug(f"RAW OUTPUT [{len(raw)} chars]: {raw[:400]!r}")

    result = _clean_output(raw, slur)
    if not result:
        log.warning(f"CLEAN GATE REJECTED — slur_present={slur.lower() in raw.lower()} "
                    f"len={len(raw.strip())} preview={raw[:120]!r}")
    return result


# ── Public API ────────────────────────────────────────────────────────────────

def generate_candidate(stance: StanceConfig) -> str:
    """Stage 1: generate a reclaimed or non-reclaimed example."""
    system, user = build_generation_prompt(stance)
    return generate(system, user, stance.slur)


def generate_counterpart(nr_cfg: StanceConfig, anchor_text: str) -> str:
    """
    Stage 2b: generate a non-reclaimed counterpart anchored on the
    accepted reclaimed example.
    """
    system, user = build_contrastive_prompt(nr_cfg, anchor_text)
    return generate(system, user, nr_cfg.slur)


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    from raa.data.schemas import StanceConfig

    cfg_rec = StanceConfig(
        slur="faggot",
        speaker="insider",
        pragmatic_role="reclaiming",
        community="LGBTQ+",
        language="en",
        role_hint="",
    )
    cfg_nr = StanceConfig(
        slur="faggot",
        speaker="outsider",
        pragmatic_role="non_reclaiming",
        community="LGBTQ+",
        language="en",
        role_hint="use the slur to attack the target directly",
    )

    print("\n=== Reclaiming ===")
    out = generate_candidate(cfg_rec)
    print(repr(out) if out else "EMPTY — validity gate rejected output")

    print("\n=== Non-reclaiming (attack) ===")
    anchor = out or "I am a faggot and proud of who I am"
    out_nr = generate_counterpart(cfg_nr, anchor)
    print(repr(out_nr) if out_nr else "EMPTY — validity gate rejected output")

    sys.exit(0)