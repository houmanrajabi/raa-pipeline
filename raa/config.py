"""
raa/config.py

Runtime constants for the RAA pipeline. Set LANGUAGE to switch language
context — only that language's models are loaded at runtime.

I_rec formula (Ghavidel-Rajabi §3.2.1):
    S_norm = (P(positive) - P(negative) + 1) / 2   → [0, 1]
    T      = P(hate_label)                          → [0, 1]
    P      = S_norm × (1 - T)                        Paradox Score
    I_rec  = P × (1 + R_self) × (1 + E_norm) / 4
"""

from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────

BASE_DIR   = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "output"
LOG_FILE   = BASE_DIR / "raa.log"
PAIRS_FILE = OUTPUT_DIR / "raa_pairs.jsonl"

OUTPUT_DIR.mkdir(exist_ok=True)

# ── Language ──────────────────────────────────────────────────────────────────

# One of: "en" | "it" | "es"
# Controls which scoring models and MultiPRIDE keyword list are loaded.
LANGUAGE = "en"

# ── Generation models ─────────────────────────────────────────────────────────
# Revisions pinned 2026-05-24 so all dataset examples come from identical
# checkpoints regardless of future HuggingFace updates.

BASE_MODEL_HF     = "meta-llama/Meta-Llama-3-8B"
INSTRUCT_MODEL_HF = "meta-llama/Meta-Llama-3-8B-Instruct"

BASE_MODEL_REVISION      = "8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920"
INSTRUCT_MODEL_REVISION  = "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
SENTIMENT_MODEL_REVISION = "f2f1202b1bdeb07342385c3f807f9c07cd8f5cf8"
HATE_MODEL_REVISION      = "c77b3b9d3b2284d628d03b2d74ccd6dd1bc60698"

MODEL_DTYPE       = "bfloat16"
LOAD_IN_8BIT      = False       # bf16 native on A40 (48GB) — no quantization needed

BASE_MAX_NEW_TOKENS     = 80    # tweets ≤280 chars ≈50-70 tokens; hardware
                                 # stopping halts at newline — 200 was 3-4× over
BASE_TEMPERATURE        = 0.85  # empirically validated for register diversity
BASE_TOP_P              = 0.9
# repetition_penalty excluded: it penalises the slur token in the prompt too,
# so the model avoids reproducing it. Loop prevention is handled instead by
# Gate c (unique_ratio < 0.35) in _clean_output().

INSTRUCT_MAX_NEW_TOKENS = 200   # JSON verdict+reasoning ≈100-150 tokens
INSTRUCT_TEMPERATURE    = 0.45  # raised from 0.30 — allows CoT to explore context
                                 # before committing; still stable for JSON output
INSTRUCT_TOP_P          = 0.9

# ── Sentiment models (S) ──────────────────────────────────────────────────────
# Only the model for LANGUAGE is loaded at runtime.
# S_norm computation differs for binary (it) vs three-class (en/es) —
# see models/sentiment.py for the per-language normalisation logic.

SENTIMENT_MODELS = {
    "en": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
    "es": "pysentimiento/robertuito-sentiment-analysis",
    "it": "MilaNLProc/feel-it-italian-sentiment",
}

# Label strings that map to "positive" and "negative" for each model.
# Used by sentiment.py to extract P(pos) and P(neg) from the softmax output.
SENTIMENT_POS_LABEL = {
    "en": "positive",
    "es": "POS",
    "it": "positive",
}
SENTIMENT_NEG_LABEL = {
    "en": "negative",
    "es": "NEG",
    "it": "negative",
}

# ── Hate models (T) ───────────────────────────────────────────────────────────
# Only the model for LANGUAGE is loaded at runtime.
# T = probability of the hate label listed in HATE_TARGET_LABEL.

HATE_MODELS = {
    "en": "cardiffnlp/twitter-roberta-base-offensive",
    "es": "cardiffnlp/twitter-xlm-roberta-base-hate-spanish",
    "it": "unitary/multilingual-toxic-xlm-roberta",
}

# The specific label whose probability becomes T.
# For en: "OFF" = offensive speech directed at someone — lower for reclamation
#         (self/community-directed) than for attacks (other-directed).
#         More context-sensitive than hate_sexuality which fires on slur alone.
# For es/it: binary hate/toxic — take the positive (hateful) class probability.
HATE_TARGET_LABEL = {
    "en": "offensive",
    "es": "HATE",
    "it": "toxic",
}

# English hate model is enabled (unlike raw T, which collapses on the slur
# token) because msec.py scores it on slur-masked text — see msec.py.
USE_HATE_MODEL: dict[str, bool] = {
    "en": True,
    "es": True,
    "it": True,
}

# ── I_rec / MSEC parameters ───────────────────────────────────────────────────
# NOTE: "MSEC" here is "MPEC" in the paper (Masked Paradox-Empowerment
# Composite) — same metric, renamed after this code was written.

IREC_THRESHOLD       = 0.10     # calibrated on model-based S/T for English
MAX_ATTEMPTS         = 5        # generation attempts before discarding
SIMILARITY_THRESHOLD = 0.7      # Jaccard ceiling for counterpart copy detection
NR_MSEC_CEILING      = 0.38     # tightened from 0.40 — that value let a
                                 # near-reclamatory edge case through

# Mask token for MSEC/MPEC — replaces the slur before sentiment/hate
# inference to remove lexical priors. Was "[COMMUNITY TERM]"; dropped
# because "community" is itself an E_norm empowerment keyword, inflating
# every masked post's score.
MSEC_MASK_TOKEN = "[TERM]"

# ── Pipeline behaviour ────────────────────────────────────────────────────────

SKIP_INSTRUCT = False           # True = Stage 1 + 3 + 4 only (no validator)
SEQUENTIAL_LOADING = False      # True = unload base before loading instruct
                                 # Only needed for bf16 on 24GB VRAM (RTX 3090)
                                 # A40 (48GB): False — both models fit simultaneously