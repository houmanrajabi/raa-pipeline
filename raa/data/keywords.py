"""
raa/data/keywords.py

Language-specific keyword lists for I_rec scoring.

Source — MultiPRIDE @ EVALITA 2026 (Ferrando et al. 2026), Table 7.
Selected by the MultiPRIDE research team through LGBTQ+ community consultation.

Matching strategy
─────────────────
scoring/irec.py lemmatises text with spaCy before matching.
Table 7 Stage 1 slurs are stored in lemma form — inflected variants
(plurals, feminine forms) are covered by lemmatisation automatically.

Three explicit additions beyond Table 7:
    "faggot" / "faggots"  — distinct lexical entry from "fag", not an
                            inflection. Most frequent English slur in the
                            corpus (470 instances, Table 6). Cannot be
                            derived by lemmatising "fag".
    "trans" (en, es)      — absent from Table 7 Stage 1 for English and
                            Spanish but present in Table 6 test-set data.

SLURS               : Table 7 Stage 1 + three additions
EMPOWERMENT_KEYWORDS: Table 7 Stage 2 
"""

# ── Slurs ─────────────────────────────────────────────────────────────────────
# Lemma forms — inflected variants resolved by spaCy lemmatisation in irec.py.
# Lowercase — matching is always case-insensitive.

SLURS: dict[str, list[str]] = {
    "en": [
        # Table 7 Stage 1 
        "fag", "bitch", "gay", "puss", "queer",
        "drag", "whore", "queen", "slut", "sissy", "slay",
        # Additions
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
