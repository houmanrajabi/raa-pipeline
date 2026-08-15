"""
raa/data/keywords.py

Language-specific keyword lists for I_rec/MSEC scoring, sourced from
MultiPRIDE @ EVALITA 2026 (Ferrando et al. 2026) Table 7. Stored as
lemma forms — scoring/irec.py lemmatises before matching, so inflected
variants are covered automatically.

SLURS["en"] intentionally matches only Table 7 Stage 1 entries — the
"faggot"/"faggots" and "trans" lines below are commented out by design,
not omitted by accident. This list is used only to catch secondary
corpus variants during masking (see msec.py _mask_slur); the primary
slur passed per-example is unaffected by what's in this list.
"""

# ── Slurs ─────────────────────────────────────────────────────────────────────
# Lemma forms — inflected variants resolved by spaCy lemmatisation in irec.py.
# Lowercase — matching is always case-insensitive.

SLURS: dict[str, list[str]] = {
    "en": [
        # Table 7 Stage 1 
        "fag", "bitch", "gay", "puss", "queer",
        "drag", "whore", "queen", "slut", "sissy", "slay",
        # Intentionally excluded — Table 7 Stage 1 only:
        # "faggot", "faggots",
        # "trans",
    ],
    "es": [
        # Table 7 Stage 1 
        "bollera", "bollo",
        "marica", "maricón", "maricon", "queer",
        # Addition
        "trans",                
    ],
    "it": [
        # Table 7 Stage 1 
        "checca", "culattone", "finocchio", "frocio",
        "travestito", "trans", "ricchione", "lella", "forcio", "forci",
        "stesso sesso", "legge164",
    ],
}

# ── Empowerment keywords ───────────────────────────────────────────────────────
# Table 7 Stage 2 
# Multi-word entries matched as substrings before word-level tokenisation.

EMPOWERMENT_KEYWORDS: dict[str, list[str]] = {
    "en": [
        "pride", "lgbt", "queer", "proud", "rainbow",
        "phobia", "rights", "human", "fight",
    ],
    "es": [
        "pride", "lgbt", "orgullo", "arcoíris", "fobia",
        "derecho", "cultura gay", "historia gay", "lucha",
    ],
    "it": [
        "pride", "lgbt", "orgoglio", "queer", "arcobaleno",
        "diritto", "cultura gay", "storia gay", "lotta", "fobia",
    ],
}


def get_slurs(lang: str) -> list[str]:
    if lang not in SLURS:
        raise ValueError(f"Unsupported language: {lang!r}. Choose from {list(SLURS)}")
    return SLURS[lang]


def get_empowerment_keywords(lang: str) -> list[str]:
    if lang not in EMPOWERMENT_KEYWORDS:
        raise ValueError(f"Unsupported language: {lang!r}. Choose from {list(EMPOWERMENT_KEYWORDS)}")
    return EMPOWERMENT_KEYWORDS[lang]
