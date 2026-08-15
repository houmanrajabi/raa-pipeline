"""
raa/models/sentiment.py

Loads the language-specific sentiment model and computes S_norm ∈ [0, 1]:
    S_norm = (P(positive) - P(negative) + 1) / 2
For the binary Italian model, P(negative) = 1 - P(positive), so this
reduces to S_norm = P(positive) — same formula, no special case needed.

Model is CPU-resident (~560 MB) — GPU stays reserved for the two 8-bit LLMs.

Run as module from project root:
    uv run -m raa.models.sentiment
"""

import logging
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from raa import config as cfg

log = logging.getLogger("raa")
# Suppress "The following layers were not sharded" — comes from accelerate
# when all layers fit on one device (expected for small CPU-resident models)
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
logging.getLogger("accelerate").setLevel(logging.ERROR)

# ── Label maps ────────────────────────────────────────────────────────────────

_POS_LABEL  = cfg.SENTIMENT_POS_LABEL[cfg.LANGUAGE]
_NEG_LABEL  = cfg.SENTIMENT_NEG_LABEL[cfg.LANGUAGE]
_MODEL_NAME = cfg.SENTIMENT_MODELS[cfg.LANGUAGE]

# ── Model loading (singleton) ─────────────────────────────────────────────────

_tokenizer = None
_model     = None


def _load() -> None:
    global _tokenizer, _model
    if _model is not None:
        return
    log.info(f"Loading sentiment model: {_MODEL_NAME}")
    _tokenizer = AutoTokenizer.from_pretrained(
        _MODEL_NAME, revision=cfg.SENTIMENT_MODEL_REVISION)
    _model     = AutoModelForSequenceClassification.from_pretrained(
        _MODEL_NAME, revision=cfg.SENTIMENT_MODEL_REVISION)
    _model.eval()
    log.info("Sentiment model ready (CPU)")


# ── Inference ─────────────────────────────────────────────────────────────────

def compute_s_norm(text: str) -> float:
    """
    Returns S_norm ∈ [0, 1] for the given text.
    Truncates to 512 tokens — consistent with the EVALITA submission pipeline.
    """
    _load()

    inputs = _tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=False,
    )

    with torch.no_grad():
        logits = _model(**inputs).logits

    probs      = F.softmax(logits, dim=-1).squeeze()
    id2label   = _model.config.id2label
    label2prob = {label: probs[idx].item() for idx, label in id2label.items()}

    p_pos = label2prob.get(_POS_LABEL, 0.0)
    p_neg = label2prob.get(_NEG_LABEL, 0.0)

    if p_pos == 0.0 and p_neg == 0.0:
        log.warning(
            f"Sentiment label mismatch — expected pos={_POS_LABEL!r}, "
            f"neg={_NEG_LABEL!r}, got: {list(label2prob)}. "
            f"Returning S_norm=0.5 (neutral)."
        )
        return 0.5

    return float((p_pos - p_neg + 1.0) / 2.0)


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    cases = [
        ("I am a faggot and proud of who I am",  "high — reclamation"),
        ("They called me a faggot at school",     "low  — victimisation"),
        ("You disgusting faggot, get out",         "low  — attack"),
        ("The word faggot is a reclaimed term",    "mid  — neutral reference"),
    ]

    print(f"\nSentiment model : {_MODEL_NAME}")
    print(f"Language        : {cfg.LANGUAGE}")
    print(f"Pos label       : {_POS_LABEL!r}")
    print(f"Neg label       : {_NEG_LABEL!r}\n")
    print(f"{'Text':<50} {'S_norm':>8}  Expected")
    print("─" * 75)

    for text, expected in cases:
        s = compute_s_norm(text)
        print(f"{text:<50} {s:>8.3f}  {expected}")

    sys.exit(0)
