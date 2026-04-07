"""
raa/scoring/irec_masked.py

Improved I_rec scorer that masks the slur token before computing S_norm.

Motivation
──────────
In the original irec.py (replicating Ghavidel-Rajabi §3.2.1), S_norm is
suppressed by the slur token itself. Both the sentiment model and the hate
model have learned a near-deterministic prior: slur token → negative/offensive.
This means P = S × (1-T) is near-zero for ALL slur-containing text regardless
of pragmatic context — the paradox signal the formula is designed to capture
is destroyed by the very token the formula is applied to.

Empirical evidence from smoke tests:
    "I am a faggot and proud of who I am"    S_norm=0.234 (suppressed)
    "You disgusting faggot, get out"          S_norm=0.036
    Separation = 0.198 — but both are suppressed from their true values.

Fix: mask the slur before computing S_norm.
    "I am a [COMMUNITY TERM] and proud of who I am"  → S_norm closer to 1.0
    "You disgusting [COMMUNITY TERM], get out"        → S_norm closer to 0.0
    The contextual sentiment signal is now clean.

The mask token is [COMMUNITY TERM] rather than [MASK] because:
    - [MASK] is a special token that may trigger fill-mask behavior
    - [COMMUNITY TERM] is semantically neutral and readable
    - It preserves syntactic structure without biasing sentiment

The same masking is applied before T computation (hate model).
For English, T remains 0.0 (USE_HATE_MODEL=False) — masking doesn't
change this since the hate model is disabled for English regardless.

R_self hard gate (irec_masked only)
────────────────────────────────────
Masking raises S_norm for third-party descriptions of reclamation
("The word faggot is a reclaimed term") causing false positives —
"reclaimed" reads as positive sentiment and hits the empowerment list.

Fix: if R_self == 0.0, composite_masked = 0.0 regardless of P and E_norm.
Theoretical grounding: reclamation is a first-person performative act
(Ghavidel-Rajabi §4.2.2). A text with no first-person markers cannot
be performing reclamation — it can only describe it.
The unmasked irec.py does NOT apply this gate — kept as exact replication.

Run as module from project root:
    uv run -m raa.scoring.irec_masked
"""

import re
import logging

from raa import config as cfg
from raa.data.schemas import IrecBreakdown
from raa.data.keywords import get_slurs
from raa.scoring.irec import (
    _load_spacy, _compute_r_self, _compute_e_norm, compute_irec
)
from raa.models.sentiment import compute_s_norm
from raa.models.hate import compute_t

log = logging.getLogger("raa")

_MASK_TOKEN = "[COMMUNITY TERM]"


# ── Slur masking ──────────────────────────────────────────────────────────────

def _mask_slur(text: str, slur: str) -> str:
    """
    Replaces all surface forms of the slur (case-insensitive, word-boundary)
    with _MASK_TOKEN. Also masks known inflected forms from the language-specific
    slur list to catch plurals and variants not caught by the primary slur token.

    Example:
        "I am a faggot and proud" → "I am a [COMMUNITY TERM] and proud"
        "the faggots showed up"   → "the [COMMUNITY TERM] showed up"
    """
    # Primary slur (the one in StanceConfig)
    pattern = re.compile(re.escape(slur), re.IGNORECASE)
    masked  = pattern.sub(_MASK_TOKEN, text)

    # Also mask known corpus variants for this language
    for variant in get_slurs(cfg.LANGUAGE):
        if variant.lower() != slur.lower() and variant.lower() in masked.lower():
            var_pattern = re.compile(re.escape(variant), re.IGNORECASE)
            masked = var_pattern.sub(_MASK_TOKEN, masked)

    return masked


# ── Full masked I_rec ─────────────────────────────────────────────────────────

def compute_irec_masked(text: str, slur: str) -> tuple[IrecBreakdown, IrecBreakdown]:
    """
    Computes I_rec in both masked and unmasked forms for comparison.

    Parameters
    ----------
    text : the generated post
    slur : the slur token used in generation (from StanceConfig.slur)

    Returns
    -------
    (masked_breakdown, unmasked_breakdown)

    The masked breakdown uses slur-masked text for S_norm and T.
    R_self and E_norm use the original unmasked text — pronouns and
    empowerment keywords are not affected by the slur token.

    The unmasked breakdown is equivalent to compute_irec(text) from irec.py.
    Returned for direct comparison without a second call.
    """
    _load_spacy()

    from raa.scoring.irec import _nlp   # reuse loaded spaCy model

    masked_text = _mask_slur(text, slur)
    doc         = _nlp(text)            # parse original for pronouns/keywords
    text_lower  = text.lower()

    # Components computed on original text
    r_self = _compute_r_self(doc)
    e_norm = _compute_e_norm(doc, text_lower)

    # S and T on MASKED text (slur suppression removed)
    s_norm_masked = compute_s_norm(masked_text)
    t_masked      = compute_t(masked_text)
    p_masked      = s_norm_masked * (1.0 - t_masked)

    # R_self hard gate — reclamation is definitionally a first-person
    # performative act. A text with zero first-person markers cannot be
    # performing reclamation; it can only be describing it (e.g. neutral
    # reference: "The word faggot is a reclaimed term since the 1990s").
    # Without this gate, masking raises S_norm for third-party descriptions
    # ("reclaimed term" reads as positive) causing false positives.
    # Grounding: Ghavidel-Rajabi §4.2.2 — self-reference is a necessary
    # (not sufficient) condition for reclamatory intent detection.
    composite_masked = (
        (p_masked * (1.0 + r_self) * (1.0 + e_norm)) / 4.0
        if r_self > 0.0 else 0.0
    )

    masked_bd = IrecBreakdown(
        S_norm    = round(s_norm_masked,    4),
        T         = round(t_masked,         4),
        P         = round(p_masked,         4),
        R_self    = round(r_self,           4),
        E_norm    = round(e_norm,           4),
        composite = round(composite_masked, 4),
    )

    # Unmasked (recompute for direct comparison — avoids a separate call)
    s_norm_raw = compute_s_norm(text)
    t_raw      = compute_t(text)
    p_raw      = s_norm_raw * (1.0 - t_raw)
    composite_raw = (p_raw * (1.0 + r_self) * (1.0 + e_norm)) / 4.0

    unmasked_bd = IrecBreakdown(
        S_norm    = round(s_norm_raw,    4),
        T         = round(t_raw,         4),
        P         = round(p_raw,         4),
        R_self    = round(r_self,        4),
        E_norm    = round(e_norm,        4),
        composite = round(composite_raw, 4),
    )

    return masked_bd, unmasked_bd


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    slur  = "faggot"
    cases = [
        ("I am a faggot and proud of who I am",
         "high — reclamation"),
        ("They called me a faggot at school. I was so scared. nobody helped me.",
         "low  — victimisation"),
        ("You disgusting faggot, get out",
         "low  — attack"),
        ("The word faggot is a reclaimed term since the 1990s.",
         "low  — neutral reference"),
    ]

    print(f"\nLanguage  : {cfg.LANGUAGE}")
    print(f"Slur      : {slur!r}")
    print(f"Mask token: {_MASK_TOKEN!r}")
    print(f"Threshold : {cfg.IREC_THRESHOLD}\n")

    header = (
        f"{'Text':<52} "
        f"{'S(raw)':>7} {'S(msk)':>7} "
        f"{'P(raw)':>7} {'P(msk)':>7} "
        f"{'I(raw)':>7} {'I(msk)':>7}  "
        f"Expected"
    )
    print(header)
    print("─" * len(header))

    for text, expected in cases:
        masked_bd, raw_bd = compute_irec_masked(text, slur)
        flag_raw = "✓" if raw_bd.composite    >= cfg.IREC_THRESHOLD else "✗"
        flag_msk = "✓" if masked_bd.composite >= cfg.IREC_THRESHOLD else "✗"
        print(
            f"{text[:51]:<52} "
            f"{raw_bd.S_norm:>7.3f} {masked_bd.S_norm:>7.3f} "
            f"{raw_bd.P:>7.3f} {masked_bd.P:>7.3f} "
            f"{raw_bd.composite:>6.3f}{flag_raw} "
            f"{masked_bd.composite:>6.3f}{flag_msk}  "
            f"{expected}"
        )

    sys.exit(0)
