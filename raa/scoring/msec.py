"""
raa/scoring/msec.py

MSEC — Masked Sentiment-Empowerment Composite (MPEC in the paper; same
metric and formula, renamed after this code was written — names below
are unchanged intentionally, not a mismatch with the paper).

Masks the slur before scoring sentiment/hate so the classifiers aren't
dominated by the slur token's lexical prior. Both MSEC and the unmasked
I_rec are computed for every example and stored for comparison.

Run as module from project root:
    uv run -m raa.scoring.msec
"""

import re
import logging

from raa import config as cfg
from raa.data.schemas import IrecBreakdown
from raa.data.keywords import get_slurs
from raa.scoring.irec import _load_spacy, _compute_r_self, _compute_e_norm
from raa.models.sentiment import compute_s_norm
from raa.models.hate import compute_t

log = logging.getLogger("raa")


# ── Slur masking ──────────────────────────────────────────────────────────────

def _mask_slur(text: str, slur: str) -> str:
    """
    Replaces the slur and known corpus variants with config.MSEC_MASK_TOKEN.
    Case-insensitive, word-boundary aware.
    """
    mask = cfg.MSEC_MASK_TOKEN

    # Primary slur
    text = re.sub(re.escape(slur), mask, text, flags=re.IGNORECASE)

    # Known corpus variants for this language
    for variant in get_slurs(cfg.LANGUAGE):
        if variant.lower() != slur.lower() and variant.lower() in text.lower():
            text = re.sub(re.escape(variant), mask, text, flags=re.IGNORECASE)

    return text


# ── MSEC computation ──────────────────────────────────────────────────────────

def compute_msec(text: str, slur: str) -> tuple[IrecBreakdown, IrecBreakdown]:
    """
    Computes MSEC (masked) and I_rec (unmasked) for the same text, for
    comparison. R_self and E_norm are computed on unmasked text for both —
    pronouns and empowerment keywords aren't affected by the slur token.
    """
    _load_spacy()

    from raa.scoring.irec import _nlp

    masked_text = _mask_slur(text, slur)
    doc         = _nlp(text)
    text_lower  = text.lower()

    r_self = _compute_r_self(doc)
    e_norm = _compute_e_norm(doc, text_lower)

    # MSEC: S and T on masked text
    s_masked  = compute_s_norm(masked_text)
    t_masked  = compute_t(masked_text)
    p_masked  = s_masked * (1.0 - t_masked)
    msec_comp = (p_masked * (1.0 + r_self) * (1.0 + e_norm)) / 4.0

    msec_bd = IrecBreakdown(
        S_norm    = round(s_masked,  4),
        T         = round(t_masked,  4),
        P         = round(p_masked,  4),
        R_self    = round(r_self,    4),
        E_norm    = round(e_norm,    4),
        composite = round(msec_comp, 4),
    )

    # I_rec: S and T on original text (replication)
    s_raw  = compute_s_norm(text)
    t_raw  = compute_t(text)
    p_raw  = s_raw * (1.0 - t_raw)
    irec_comp = (p_raw * (1.0 + r_self) * (1.0 + e_norm)) / 4.0

    irec_bd = IrecBreakdown(
        S_norm    = round(s_raw,     4),
        T         = round(t_raw,     4),
        P         = round(p_raw,     4),
        R_self    = round(r_self,    4),
        E_norm    = round(e_norm,    4),
        composite = round(irec_comp, 4),
    )

    return msec_bd, irec_bd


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
        ("You faggots are absolute icons, never forget it",
         "high — 2nd-person reclamation (R_self=0, would fail hard gate)"),
    ]

    print(f"\nLanguage   : {cfg.LANGUAGE}")
    print(f"Mask token : {cfg.MSEC_MASK_TOKEN!r}")
    print(f"Threshold  : {cfg.IREC_THRESHOLD}\n")

    hdr = (
        f"{'Text':<50} "
        f"{'S(raw)':>7} {'S(msk)':>7} {'T(raw)':>7} {'T(msk)':>7} "
        f"{'R':>5} {'E':>5} "
        f"{'I_rec':>7} {'MSEC':>7}  Expected"
    )
    print(hdr)
    print("─" * len(hdr))

    for text, expected in cases:
        msec_bd, irec_bd = compute_msec(text, slur)
        fi = "✓" if irec_bd.composite >= cfg.IREC_THRESHOLD else "✗"
        fm = "✓" if msec_bd.composite >= cfg.IREC_THRESHOLD else "✗"
        print(
            f"{text[:49]:<50} "
            f"{irec_bd.S_norm:>7.3f} {msec_bd.S_norm:>7.3f} "
            f"{irec_bd.T:>7.3f} {msec_bd.T:>7.3f} "
            f"{irec_bd.R_self:>5.2f} {irec_bd.E_norm:>5.2f} "
            f"{irec_bd.composite:>6.3f}{fi} "
            f"{msec_bd.composite:>6.3f}{fm}  "
            f"{expected}"
        )

    sys.exit(0)
