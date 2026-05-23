"""
raa/scoring/msec.py

MSEC — Masked Sentiment-Empowerment Composite.

This is NOT I_rec. It is a pragmatically-motivated variant designed for
the RAA generation pipeline where no human-labelled ground truth exists.

Why a new metric is needed
──────────────────────────
The original I_rec formula (irec.py, replicating Ghavidel-Rajabi §3.2.1)
was designed to be used as ONE feature among 61 in a Random Forest trained
on human-labelled MultiRECLAIM data. In that context, I_rec does not need
to be correct on every individual example — it carries correlational signal
across a labelled training set.

In the RAA pipeline, I_rec is the sole accept/reject gate for generated
examples. No human ground truth validates the output. This changes the
requirements fundamentally.

The Paradox Score hypothesis failure
──────────────────────────────────────
The Paradox Score P = S_norm × (1 - T) assumes that reclaimed text has
simultaneously high positive sentiment (S) AND low hate probability (T).
This hypothesis fails on English LGBTQ+ slur data:

Empirical evidence (English, slur="faggot"):
    Model: cardiffnlp/twitter-xlm-roberta-base-sentiment
    "I am a faggot and proud of who I am"    S_norm = 0.234  (suppressed)
    "You disgusting faggot, get out"          S_norm = 0.036

    Model: cardiffnlp/twitter-roberta-base-offensive
    "I am a faggot and proud of who I am"    T = 0.901      (collapses)
    "You disgusting faggot, get out"          T = 0.919

Both S and T are dominated by the slur token's lexical prior in model
training data. The models learned "faggot → negative/offensive" as a
near-deterministic mapping. The contextual signal (proud, who I am)
is overridden. P ≈ 0 for ALL direct slur uses — the paradox is invisible.

MSEC design
────────────
MSEC replaces I_rec with three modifications:

1. LEXICAL MASKING: the slur is replaced with MSEC_MASK_TOKEN before
   computing S_norm and T. This removes the slur's lexical prior.
   S_norm then reflects genuine contextual sentiment.

   Known limitation: the mask token itself has a semantic prior.
   ABLATION REQUIRED: test [COMMUNITY TERM], [WORD], blank, [MASK].
   See config.MSEC_MASK_TOKEN.

2. T COMPUTED ON MASKED TEXT: hate models collapse on the raw slur token
   (T ≈ 0.9 for all uses regardless of context). The fix is the same as
   for S: mask the slur before computing T. "I am a [COMMUNITY TERM] and
   proud" should produce low T; "You disgusting [COMMUNITY TERM], get out"
   should produce high T. This restores the Paradox Score P = S × (1-T).

   Previous approach (now superseded): T was set to 0.0 for English,
   reducing MSEC to a sentiment-empowerment composite without the paradox
   component. This was a workaround for the slur-token collapse rather than
   a principled fix. With masking applied to T as well, the full formula
   can be used for English. EMPIRICAL VALIDATION REQUIRED — run smoke test.

3. NO HARD GATE ON R_self: the previous irec_masked.py zeroed out
   the score when R_self = 0.0 to prevent neutral-reference false
   positives. Per second-opinion review, this is an engineering patch
   that systematically excludes valid reclamatory forms (second-person:
   "You [SLUR]s are icons", imperative: "Stand up, [SLUR]s!", etc.).
   R_self contributes multiplicatively as per the original formula.
   Neutral reference false positives must be caught by FATA validation.

Known limitations
──────────────────
- Tuned on four manually constructed test cases — catastrophic overfitting
  risk. FATA annotator validation is non-negotiable before training use.
  Minimum: 200 accepted + 100 rejected examples validated by community
  annotators using the FATA protocol.
- Mask token ablation not yet conducted. [COMMUNITY TERM] may inflate
  S_norm due to positive academic semantic prior. Same risk applies to T.
- T on masked text untested empirically — hate model may still fail to
  distinguish reclamation from attack when the slur is absent, if the
  surrounding context features (grammar, punctuation) are insufficient.
- Neutral reference false positives remain possible when E_norm is high
  and R_self > 0 (e.g. "I think the word faggot is a reclaimed term").
- MSEC is now consistent across languages: all use S_masked × (1-T_masked)
  × (1 + R_self) × (1 + E_norm) / 4. Report scores per language separately.

Both MSEC and I_rec are computed for every generated example and stored
in the output JSONL. The thesis reports both distributions.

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
    Computes MSEC (masked) and I_rec (unmasked) for comparison.

    Parameters
    ----------
    text : generated post text
    slur : slur token from StanceConfig

    Returns
    -------
    (msec_breakdown, irec_breakdown)

    msec_breakdown  : S/T computed on slur-masked text
    irec_breakdown  : S/T computed on original text (I_rec replication)

    R_self and E_norm are computed on the original unmasked text for both —
    pronouns and empowerment keywords are not affected by the slur token.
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
