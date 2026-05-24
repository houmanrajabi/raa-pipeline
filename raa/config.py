"""
raa/config.py

All runtime constants for the RAA pipeline.
Edit LANGUAGE to switch language context. Only the models for the active
language are loaded at runtime — no memory overhead for unused languages.

─────────────────────────────────────────────────────────────────────────────
Memory layout (RTX 3090, 24GB) for LANGUAGE = "en"
─────────────────────────────────────────────────────────────────────────────
    Base model      (8-bit LLM)     ~8.0 GB
    Instruct model  (8-bit LLM)     ~8.0 GB
    Sentiment model (~560 MB each)  ~0.6 GB
    Hate model      (~560 MB each)  ~0.6 GB
    Activations / overhead          ~6.0 GB
    ────────────────────────────────────────
    Total                          ~23.2 GB  ✓

─────────────────────────────────────────────────────────────────────────────
I_rec formula (Ghavidel-Rajabi §3.2.1)
─────────────────────────────────────────────────────────────────────────────
    S_continuous = P(positive) - P(negative)   ← full softmax, NOT argmax
    S_norm       = (S_continuous + 1) / 2      → [0, 1]
    T            = P(hate_label)               → [0, 1]
    P            = S_norm × (1 - T)            Paradox Score
    I_rec        = P × (1 + R_self) × (1 + E_norm) / 4

    Divergences from the EVALITA submission (documented for thesis §3):
    1. S is continuous (P(pos)-P(neg)) not discrete argmax {0, 0.5, 1.0}
    2. E is normalised to [0,1]; raw count in submission breaks boundedness
    3. R_self = first_person / all_pronouns (bounded); submission ambiguous
    4. No VADER fallback — continuous S eliminates the need
    5. Language-specific models instead of one multilingual model for all
    6. T uses hate_sexuality class (en) not hate-against-women/immigrants

─────────────────────────────────────────────────────────────────────────────
Model choices — critical notes
─────────────────────────────────────────────────────────────────────────────
    SENTIMENT
      en: twitter-xlm-roberta-base-sentiment  — multilingual, Twitter-trained
          labels: Negative / Neutral / Positive
          S_continuous = P(Positive) - P(Negative)

      es: robertuito-sentiment-analysis        — 500M Spanish tweets, TASS 2020
          labels: NEG / NEU / POS
          S_continuous = P(POS) - P(NEG)

      it: feel-it-italian-sentiment            — UmBERTo, Italian Twitter,
          labels: negative / positive  (binary) SENTIPOLC16, MilaNLP (same
          S_norm = P(positive)  directly       group as MultiPRIDE task)

    HATE  (T = probability of the relevant hate label)
      en: twitter-roberta-base-offensive      — measures whether speech is
          T = P(OFF)                            directed offensively AT someone.
                                               Reclamation is self/community-
                                               directed → lower T. Attacks are
                                               other-directed → higher T.
                                               More context-sensitive than
                                               hate_sexuality which fires on
                                               the slur token regardless of
                                               pragmatic direction.

      es: twitter-xlm-roberta-base-hate-spanish — XLM-R fine-tuned on
          T = P(HATE)                            HaterNet + SemEval 2019
                                                 Spanish subset. Twitter-
                                                 trained, same CardiffNLP
                                                 ecosystem.

      it: unitary/multilingual-toxic-xlm-roberta — best available for Italian.
          T = P(toxic)                            Not hate-specific but covers
                                                  toxicity in Italian. Document
                                                  as limitation in thesis §5.5.

    Domain caveat (all hate models): trained on data where LGBTQ+ slurs
    appear in hate contexts. None distinguish reclaimed from hateful use.
    T variance comes from surrounding context toxicity, not slur presence.
    P = S × (1-T) is informative only when explicit toxicity markers differ.
    Acknowledge this in thesis — I_rec is a heuristic, not a classifier.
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
# Both loaded simultaneously at startup in bf16 on A40 (48GB VRAM).
# Revisions pinned from hf_cache/hub/models--*/refs/main on 2026-05-24
# before final generation run — ensures all dataset examples come from
# identical model checkpoints regardless of future HuggingFace updates.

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
BASE_REPETITION_PENALTY = 1.3   # token-level: penalises previously seen tokens
                                 # 1.2 insufficient for base model loops; 1.3
                                 # suppresses without degrading short-text quality
BASE_NO_REPEAT_NGRAM    = 4     # phrase-level: blocks any 4-gram from repeating
                                 # catches "I'm a faggot. I'm a faggot." loops
                                 # without penalising legitimate word reuse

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

# T (hate/offensive probability) is disabled for English.
# Empirical finding: both twitter-roberta-base-offensive and
# twitter-roberta-base-hate-latest-st collapse on the slur token itself
# (T ≈ 0.9 for reclamation, victimisation, and attack alike),
# providing no discriminative signal for English LGBTQ+ slur contexts.
# For English: P = S_norm directly (T = 0.0).
# For Spanish/Italian: P = S_norm × (1 - T) as per the original formula.
# Document as a limitation and empirical finding in thesis §5.5.
USE_HATE_MODEL: dict[str, bool] = {
    "en": True,   # Re-enabled: T was disabled because the slur token collapsed
                  # scores (T≈0.9 for ALL uses). Root cause was the token, not
                  # the model. msec.py now passes masked text to compute_t(),
                  # which removes the slur prior. T on masked text reflects
                  # genuine contextual toxicity — restoring the Paradox Score.
                  # EMPIRICAL VALIDATION REQUIRED: smoke test msec.py first.
    "es": True,
    "it": True,
}

# ── I_rec / MSEC parameters ───────────────────────────────────────────────────

IREC_THRESHOLD       = 0.10     # calibrated on model-based S/T for English
                                # (rule-based test harness used 0.25 —
                                # that assumed higher P values than models produce)
MAX_ATTEMPTS         = 5        # generation attempts before discarding
SIMILARITY_THRESHOLD = 0.7      # Jaccard ceiling for counterpart copy detection
NR_MSEC_CEILING      = 0.38    # tightened from 0.40 — "She's a slut and she's proud"
                                 # scored exactly 0.400 and passed despite being
                                 # near-reclamatory. 0.38 excludes that edge case
                                 # while keeping victimisation (0.01–0.15) clear.
                                # drift. Attacks/victimisation typically score
                                # 0.01–0.25; genuine reclamation scores > 0.50.

# Mask token for MSEC (Masked Sentiment-Empowerment Composite).
# Replaces the slur before sentiment/hate inference to remove lexical priors.
# ABLATION REQUIRED before thesis submission — test all four values and report:
#   "[TERM]"            — current choice: neutral, no empowerment keywords,
#                         no sentiment prior. "[COMMUNITY TERM]" contained
#                         "community" which is in the E_norm keyword list —
#                         every masked post gained artificial E_norm inflation.
#   "[COMMUNITY TERM]"  — previous choice; abandoned: "community" keyword inflates E_norm
#   "[WORD]"            — neutral alternative
#   " "                 — blank space, preserves grammar minimally
#   "[MASK]"            — RoBERTa special token, may trigger fill-mask behaviour
MSEC_MASK_TOKEN = "[TERM]"

# ── Pipeline behaviour ────────────────────────────────────────────────────────

SKIP_INSTRUCT = False           # True = Stage 1 + 3 + 4 only (no validator)
SEQUENTIAL_LOADING = False      # True = unload base before loading instruct
                                 # Only needed for bf16 on 24GB VRAM (RTX 3090)
                                 # A40 (48GB): False — both models fit simultaneously