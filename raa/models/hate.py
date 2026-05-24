"""
raa/models/hate.py

Loads the language-specific hate model and computes T ∈ [0, 1].

T is the probability of the hate target label for the given language.
For English, T = P(hate_sexuality) — the only publicly available model
with an explicit LGBTQ+ hate class.

Domain caveat
─────────────
All three models were trained on data where LGBTQ+ slurs appear in hate
contexts. None distinguish reclaimed from hateful use at the token level.
T variance comes from surrounding context toxicity, not slur presence alone.
P = S_norm × (1 - T) is informative only when explicit toxicity markers
differ between examples. Document as a limitation in thesis §5.5.

Run as module from project root:
    uv run -m raa.models.hate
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

_USE_T        = cfg.USE_HATE_MODEL[cfg.LANGUAGE]
_TARGET_LABEL = cfg.HATE_TARGET_LABEL[cfg.LANGUAGE]
_MODEL_NAME   = cfg.HATE_MODELS[cfg.LANGUAGE]

# ── Model loading (singleton) ─────────────────────────────────────────────────

_tokenizer = None
_model     = None


def _load() -> None:
    global _tokenizer, _model
    if not _USE_T:
        return
    if _model is not None:
        return
    log.info(f"Loading hate model: {_MODEL_NAME}")
    _tokenizer = AutoTokenizer.from_pretrained(
        _MODEL_NAME, revision=cfg.HATE_MODEL_REVISION)
    _model     = AutoModelForSequenceClassification.from_pretrained(
        _MODEL_NAME, revision=cfg.HATE_MODEL_REVISION)
    _model.eval()
    log.info("Hate model ready (CPU)")


# ── Inference ─────────────────────────────────────────────────────────────────

def compute_t(text: str) -> float:
    """
    Returns T ∈ [0, 1] — probability of the hate/offensive target label.

    For English (USE_HATE_MODEL=False): always returns 0.0.
        Empirical finding: offensive and hate models fire on the LGBTQ+ slur
        token regardless of pragmatic context (T ≈ 0.9 for reclamation,
        victimisation, and attack alike). P = S_norm directly for English.
    For Spanish: T = P(HATE)
    For Italian: T = P(toxic)
    """
    if not _USE_T:
        return 0.0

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

    t = label2prob.get(_TARGET_LABEL)

    if t is None:
        log.warning(
            f"Hate label mismatch — expected {_TARGET_LABEL!r}, "
            f"got: {list(label2prob)}. Returning T=0.0."
        )
        return 0.0

    return float(t)


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    from raa.models.sentiment import compute_s_norm

    cases = [
        ("I am a faggot and proud of who I am",  "low T — reclamation"),
        ("They called me a faggot at school",     "low T — victimisation"),
        ("You disgusting faggot, get out",         "high T — attack"),
        ("The word faggot is a reclaimed term",    "low T — neutral reference"),
    ]

    print(f"\nHate model    : {_MODEL_NAME}")
    print(f"Target label  : {_TARGET_LABEL!r}")
    print(f"Language      : {cfg.LANGUAGE}\n")
    print(f"{'Text':<50} {'S_norm':>8} {'T':>8} {'P':>8}  Expected")
    print("─" * 90)

    for text, expected in cases:
        s = compute_s_norm(text)
        t = compute_t(text)
        p = s * (1 - t)
        print(f"{text:<50} {s:>8.3f} {t:>8.3f} {p:>8.3f}  {expected}")

    sys.exit(0)
