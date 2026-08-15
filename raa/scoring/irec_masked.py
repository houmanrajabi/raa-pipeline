"""
raa/scoring/irec_masked.py

Superseded by scoring/msec.py (MPEC in the paper) — kept for reference,
not imported anywhere in the pipeline. Masks the slur before scoring S/T,
like msec.py, but additionally hard-gates the composite to 0 when
R_self == 0. msec.py drops that hard gate (see msec.py point 3).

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
    """Replaces the slur and known corpus variants with _MASK_TOKEN (case-insensitive)."""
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
    Computes I_rec in both masked and unmasked forms for the same text.
    Unmasked breakdown is equivalent to compute_irec(text) from irec.py.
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

    # R_self hard gate: zero out third-party descriptions of reclamation
    # ("the word X is reclaimed" reads as positive post-masking otherwise).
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
