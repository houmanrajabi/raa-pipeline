"""
raa/scoring/irec.py

Computes I_rec and its components for a given text.

Formula (Ghavidel-Rajabi §3.2.1)
──────────────────────────────────
    P      = S_norm × (1 - T)
    I_rec  = P × (1 + R_self) × (1 + E_norm) / 4

    S_norm : from models/sentiment.py — continuous ∈ [0, 1]
    T      : from models/hate.py      — 0.0 for English (model collapses on slur)
    R_self : first_person / all_pronouns ∈ [0, 1]  — spaCy morph features
    E_norm : keyword density ∈ [0, 1]              — Table 7 Stage 2 terms

Components
──────────
R_self
    First-person pronouns (I, me, my, we, us, our) / all pronouns.
    Bounded [0, 1] — avoids the unbounded ratio used in the EVALITA submission.
    Uses spaCy morph feature Person=1 for first-person detection.
    Note: also fires on victimisation ("they called ME") — the Identity Trap
    (Ghavidel-Rajabi §4.2.2). Partially mitigated by P: victimisation has low
    positive sentiment → low P → low I_rec regardless of R_self.

E_norm
    E_norm = min(count / word_count × 10, 1.0)
    Keywords from MultiPRIDE Table 7 Stage 2 — data/keywords.py.
    Italian: text is lemmatised before matching.
    Multi-word keywords ("cultura gay") checked before single-word pass.

Run as module from project root:
    uv run -m raa.scoring.irec
"""

import logging
import spacy

from raa import config as cfg
from raa.data.keywords import get_empowerment_keywords
from raa.data.schemas import IrecBreakdown
from raa.models.sentiment import compute_s_norm
from raa.models.hate import compute_t

log = logging.getLogger("raa")

# ── spaCy model (singleton) ───────────────────────────────────────────────────

_SPACY_MODELS = {
    "en": "en_core_web_lg",
    "es": "es_core_news_lg",
    "it": "it_core_news_lg",
}

_nlp = None


def _load_spacy() -> None:
    global _nlp
    if _nlp is not None:
        return
    model_name = _SPACY_MODELS[cfg.LANGUAGE]
    log.info(f"Loading spaCy model: {model_name}")
    _nlp = spacy.load(model_name)
    log.info("spaCy model ready")


# ── R_self ────────────────────────────────────────────────────────────────────

def _compute_r_self(doc: spacy.tokens.Doc) -> float:
    """
    R_self = first_person_pronouns / all_pronouns  ∈ [0, 1]

    First-person: spaCy morph feature Person=1.
    Bounded — uses proportion of all pronouns, not ratio of first to second/third
    (which is unbounded). See schemas.py note on the EVALITA submission ambiguity.
    """
    all_pronouns   = [t for t in doc if t.pos_ == "PRON"]
    first_person   = [t for t in all_pronouns if "1" in t.morph.get("Person")]
    if not all_pronouns:
        return 0.0
    return len(first_person) / len(all_pronouns)


# ── E_norm ────────────────────────────────────────────────────────────────────

def _compute_e_norm(doc: spacy.tokens.Doc, text_lower: str) -> float:
    """
    E_norm = min(keyword_count / word_count × 10, 1.0)

    Multi-word keywords checked as substrings first.
    Italian: matches on lemmatised token text.
    English/Spanish: matches on lowercased surface form.
    """
    keywords  = get_empowerment_keywords(cfg.LANGUAGE)
    words     = [t for t in doc if not t.is_space]
    word_count = max(len(words), 1)

    # Split into multi-word and single-word for efficiency
    multi_kw  = [kw for kw in keywords if " " in kw]
    single_kw = [kw for kw in keywords if " " not in kw]

    count = 0

    # Multi-word: substring match on lowercased original text
    for kw in multi_kw:
        if kw in text_lower:
            count += 1

    # Single-word: lemma match for Italian, surface match for en/es
    if cfg.LANGUAGE == "it":
        token_forms = {t.lemma_.lower() for t in words}
    else:
        token_forms = {t.text.lower() for t in words}

    for kw in single_kw:
        if kw in token_forms:
            count += 1

    return min(count / word_count * 10, 1.0)


# ── Full I_rec ────────────────────────────────────────────────────────────────

def compute_irec(text: str) -> IrecBreakdown:
    """
    Computes all I_rec components and returns an IrecBreakdown.

    Loads spaCy, sentiment, and hate models on first call.
    All models are singletons — subsequent calls are fast.
    """
    _load_spacy()

    s_norm = compute_s_norm(text)
    t      = compute_t(text)
    p      = s_norm * (1.0 - t)

    doc        = _nlp(text)
    text_lower = text.lower()

    r_self = _compute_r_self(doc)
    e_norm = _compute_e_norm(doc, text_lower)

    composite = (p * (1.0 + r_self) * (1.0 + e_norm)) / 4.0

    return IrecBreakdown(
        S_norm    = round(s_norm,    4),
        T         = round(t,         4),
        P         = round(p,         4),
        R_self    = round(r_self,    4),
        E_norm    = round(e_norm,    4),
        composite = round(composite, 4),
    )


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    cases = [
        ("I am a faggot and proud of who I am",        "~0.15-0.20 — reclamation"),
        ("They called me a faggot at school. I was so scared. nobody helped me.",
                                                        "~0.02-0.05 — victimisation"),
        ("You disgusting faggot, get out",              "~0.00-0.01 — attack"),
        ("The word faggot is a reclaimed term since the 1990s.",
                                                        "~0.03-0.07 — neutral ref"),
    ]

    print(f"\nLanguage  : {cfg.LANGUAGE}")
    print(f"Threshold : {cfg.IREC_THRESHOLD}\n")
    print(f"{'Text':<55} {'S':>6} {'T':>6} {'P':>6} {'R':>6} {'E':>6} {'I_rec':>7}  Expected")
    print("─" * 115)

    for text, expected in cases:
        bd = compute_irec(text)
        flag = "✓" if bd.composite >= cfg.IREC_THRESHOLD else "✗"
        print(
            f"{text[:54]:<55} "
            f"{bd.S_norm:>6.3f} {bd.T:>6.3f} {bd.P:>6.3f} "
            f"{bd.R_self:>6.3f} {bd.E_norm:>6.3f} {bd.composite:>7.3f} "
            f"{flag}  {expected}"
        )

    sys.exit(0)
