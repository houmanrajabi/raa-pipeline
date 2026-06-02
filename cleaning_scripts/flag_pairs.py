"""
flag_pairs.py
─────────────────────────────────────────────────────────────────────────────
Flags problematic contrastive pairs in raa_clean.json under three criteria:

  1. inverted_pair      — NR MSEC > REC MSEC
                          The non-reclaimed counterpart scores higher on the
                          reclamation metric than the reclaimed anchor.

  2. suspicious_nr_msec — NR MSEC > 0.25
                          The counterpart may have drifted toward reclamation;
                          the MPEC ceiling gate (0.38) did not catch it.

  3. near_identical     — Jaccard(rec_text, nr_text) > 0.55
                          The two texts are too lexically similar to form a
                          valid contrastive pair.

A pair may be flagged for more than one reason; multi-flagged pairs are the
most serious quality failures.  Output is written to flagged_pairs.json.

Usage
─────
    python flag_pairs.py                          # uses defaults below
    python flag_pairs.py --input  raa_clean.json  \\
                         --output flagged_pairs.json \\
                         --nr-msec-ceiling 0.25   \\
                         --jaccard-threshold 0.55

Output schema (one object per flagged pair)
───────────────────────────────────────────
    slur                str
    pair_index          int   — position inside pairs_by_slur[slur]
    rec_text            str
    nr_text             str
    nr_role_hint        str
    rec_msec            float
    nr_msec             float
    rec_S / rec_T / rec_P / rec_R / rec_E   float  (MPEC components)
    nr_S  / nr_T                             float
    rec_attempts        int
    nr_attempts         int
    flag_reasons        list[str]
    jaccard_similarity  float
    msec_delta          float  (nr_msec − rec_msec; positive = inverted)
"""

import argparse
import json
from collections import Counter
from pathlib import Path


# ── helpers ──────────────────────────────────────────────────────────────────

def jaccard(text_a: str, text_b: str) -> float:
    """Word-level Jaccard similarity between two strings."""
    set_a = set(text_a.lower().split())
    set_b = set(text_b.lower().split())
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def flatten_pairs(data: dict) -> list[dict]:
    """
    Flatten pairs_by_slur into a list of dicts, each containing all fields
    needed for flagging plus pre-computed Jaccard similarity.
    """
    flat = []
    for slur, pairs in data["pairs_by_slur"].items():
        for i, p in enumerate(pairs):
            rec  = p["reclaimed"]
            nr   = p["non_reclaimed"]
            flat.append({
                "slur":         slur,
                "pair_index":   i,
                "rec_text":     rec["text"],
                "nr_text":      nr["text"],
                "nr_role_hint": nr["stance"]["role_hint"],
                # MPEC components — reclaimed side
                "rec_msec": round(rec["msec"]["composite"], 4),
                "rec_S":    round(rec["msec"]["S_norm"],    4),
                "rec_T":    round(rec["msec"]["T"],         4),
                "rec_P":    round(rec["msec"]["P"],         4),
                "rec_R":    round(rec["msec"]["R_self"],    4),
                "rec_E":    round(rec["msec"]["E_norm"],    4),
                # MPEC components — non-reclaimed side
                "nr_msec":  round(nr["msec"]["composite"], 4),
                "nr_S":     round(nr["msec"]["S_norm"],    4),
                "nr_T":     round(nr["msec"]["T"],         4),
                # generation metadata
                "rec_attempts": rec["attempts"],
                "nr_attempts":  nr["attempts"],
            })
    return flat


def flag_pairs(
    flat: list[dict],
    nr_msec_ceiling: float,
    jaccard_threshold: float,
) -> list[dict]:
    """
    Apply the three flagging criteria to every pair.
    Returns only pairs that triggered at least one criterion,
    sorted by (number of flags DESC, nr_msec DESC).
    """
    flagged = []

    for p in flat:
        reasons = []
        j = jaccard(p["rec_text"], p["nr_text"])

        if p["nr_msec"] > p["rec_msec"]:
            reasons.append("inverted_pair")

        if p["nr_msec"] > nr_msec_ceiling:
            reasons.append("suspicious_nr_msec")

        if j > jaccard_threshold:
            reasons.append("near_identical")

        if reasons:
            flagged.append({
                **p,
                "flag_reasons":       reasons,
                "jaccard_similarity": round(j, 3),
                "msec_delta":         round(p["nr_msec"] - p["rec_msec"], 4),
            })

    flagged.sort(key=lambda x: (-len(x["flag_reasons"]), -x["nr_msec"]))
    return flagged


def build_output(
    flagged: list[dict],
    nr_msec_ceiling: float,
    jaccard_threshold: float,
) -> dict:
    """Wrap flagged pairs with a metadata header."""
    reason_counts = Counter(
        reason
        for p in flagged
        for reason in p["flag_reasons"]
    )
    return {
        "meta": {
            "total_flagged": len(flagged),
            "thresholds": {
                "nr_msec_ceiling":   nr_msec_ceiling,
                "jaccard_threshold": jaccard_threshold,
            },
            "flag_criteria": {
                "inverted_pair": (
                    "NR MSEC > REC MSEC — non-reclaimed counterpart scores "
                    "higher on the reclamation metric than the reclaimed anchor"
                ),
                "suspicious_nr_msec": (
                    f"NR MSEC > {nr_msec_ceiling} — counterpart may have "
                    "drifted toward reclamation; MPEC ceiling gate did not catch it"
                ),
                "near_identical": (
                    f"Jaccard similarity > {jaccard_threshold} — rec and NR texts "
                    "are too lexically similar to form a valid contrastive pair"
                ),
            },
            "counts_by_reason": {
                "inverted_pair":      reason_counts.get("inverted_pair", 0),
                "suspicious_nr_msec": reason_counts.get("suspicious_nr_msec", 0),
                "near_identical":     reason_counts.get("near_identical", 0),
                "multi_flagged": sum(
                    1 for p in flagged if len(p["flag_reasons"]) > 1
                ),
            },
            "counts_by_slur": dict(
                sorted(Counter(p["slur"] for p in flagged).items())
            ),
        },
        "flagged_pairs": flagged,
    }


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Flag problematic contrastive pairs in raa_clean.json"
    )
    parser.add_argument(
        "--input",  default="data/processed/raa_clean.json",
        help="Path to raa_clean.json (default: data/processed/raa_clean.json)"
    )
    parser.add_argument(
        "--output", default="data/final/flagged_pairs.json",
        help="Path for output file (default: flagged_pairs.json)"
    )
    parser.add_argument(
        "--nr-msec-ceiling", type=float, default=0.25,
        help="NR MSEC threshold for suspicious_nr_msec flag (default: 0.25)"
    )
    parser.add_argument(
        "--jaccard-threshold", type=float, default=0.55,
        help="Jaccard threshold for near_identical flag (default: 0.55)"
    )
    args = parser.parse_args()

    input_path  = Path(args.input)
    output_path = Path(args.output)

    print(f"Loading {input_path} ...")
    with input_path.open(encoding="utf-8") as f:
        data = json.load(f)

    flat    = flatten_pairs(data)
    flagged = flag_pairs(flat, args.nr_msec_ceiling, args.jaccard_threshold)
    output  = build_output(flagged, args.nr_msec_ceiling, args.jaccard_threshold)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    meta = output["meta"]
    print(f"\nResults")
    print(f"  Total pairs scanned : {len(flat)}")
    print(f"  Total flagged        : {meta['total_flagged']}")
    print(f"  inverted_pair        : {meta['counts_by_reason']['inverted_pair']}")
    print(f"  suspicious_nr_msec   : {meta['counts_by_reason']['suspicious_nr_msec']}")
    print(f"  near_identical       : {meta['counts_by_reason']['near_identical']}")
    print(f"  multi-flagged        : {meta['counts_by_reason']['multi_flagged']}")
    print(f"\nSaved → {output_path}")


if __name__ == "__main__":
    main()