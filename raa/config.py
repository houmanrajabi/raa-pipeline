"""
raa/config.py

All runtime constants for the RAA pipeline.
Edit LANGUAGE to switch language context.
─────────────────────────────────────────────────────────────────────────────
I_rec formula (Ghavidel-Rajabi §3.2.1)
─────────────────────────────────────────────────────────────────────────────
    S_continuous = P(positive) - P(negative)   ← full softmax, NOT argmax
    S_norm       = (S_continuous + 1) / 2      → [0, 1]
    T            = P(hate_label)               → [0, 1]
    P            = S_norm × (1 - T)            Paradox Score
    I_rec        = P × (1 + R_self) × (1 + E_norm) / 4

    1. S is continuous 
    2. E is normalised to [0,1]
    3. R_self = first_person / all_pronouns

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
      en: twitter-roberta-base-hate-latest-st — multiclass SuperTweetEval
          T = P(hate_sexuality)               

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
# Both loaded simultaneously at startup in 8-bit (bitsandbytes).
# Pin MODEL_REVISION to a commit hash before the final paper run:
#   huggingface.co/meta-llama/Meta-Llama-3-8B → Files and versions → copy hash

BASE_MODEL_HF     = "meta-llama/Meta-Llama-3-8B"
INSTRUCT_MODEL_HF = "meta-llama/Meta-Llama-3-8B-Instruct"
MODEL_REVISION    = None        
MODEL_DTYPE       = "bfloat16"
LOAD_IN_8BIT      = True        

BASE_MAX_NEW_TOKENS     = 200
BASE_TEMPERATURE        = 0.85
BASE_TOP_P              = 0.9

INSTRUCT_MAX_NEW_TOKENS = 300
INSTRUCT_TEMPERATURE    = 0.3
INSTRUCT_TOP_P          = 0.9

# ── Sentiment models (S) ──────────────────────────────────────────────────────
# Only the model for LANGUAGE is loaded at runtime.
# S_norm computation differs for binary (it) vs three-class (en/es)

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
    "en": "cardiffnlp/twitter-roberta-base-hate-latest-st",
    "es": "cardiffnlp/twitter-xlm-roberta-base-hate-spanish",
    "it": "unitary/multilingual-toxic-xlm-roberta",
}

# The specific label whose probability becomes T.
# For en: hate_sexuality targets LGBTQ+ hate specifically.
# For es/it: binary hate/toxic — take the positive (hateful) class probability.
HATE_TARGET_LABEL = {
    "en": "hate_sexuality",
    "es": "HATE",
    "it": "toxic",
}

# ── I_rec parameters ──────────────────────────────────────────────────────────

IREC_THRESHOLD       = 0.25     # Label-1 acceptance floor (multiplicative)
MAX_ATTEMPTS         = 3        # generation attempts before discarding
SIMILARITY_THRESHOLD = 0.7      # Jaccard ceiling for counterpart copy detection

# ── Pipeline behaviour ────────────────────────────────────────────────────────

SKIP_INSTRUCT = False           # True = Stage 1 + 3 + 4 only (no validator)
