"""
filter_inverted.py

Drops pairs where the non-reclaimed counterpart scores a higher MSEC/MPEC
composite than its reclaimed anchor (inverted — the pairing failed), and
writes a per-pair report of what was dropped and why.
"""

import json
import sys
from pathlib import Path

INPUT_PATH  = Path("data/processed/raa_clean.jsonl")
OUTPUT_JSONL = Path("data/final/clean_inverted_pairs.jsonl")
OUTPUT_REPORT = Path("data/final/inverted_pairs_report.txt")

kept    = []
dropped = []

with INPUT_PATH.open() as f:
    for lineno, raw in enumerate(f, 1):
        raw = raw.strip()
        if not raw:
            continue
        pair = json.loads(raw)

        rec_score = pair["reclaimed"]["msec"]["composite"]
        nr_score  = pair["non_reclaimed"]["msec"]["composite"]

        if nr_score > rec_score:
            dropped.append((lineno, pair, rec_score, nr_score))
        else:
            kept.append(pair)

# ── Write filtered JSONL ─────────────────────────────────────────────────────
OUTPUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT_JSONL.open("w") as f:
    for pair in kept:
        f.write(json.dumps(pair, ensure_ascii=False) + "\n")

# ── Write report ─────────────────────────────────────────────────────────────
total   = len(kept) + len(dropped)
with OUTPUT_REPORT.open("w") as f:
    f.write("=" * 70 + "\n")
    f.write("INVERTED PAIR REMOVAL REPORT\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"  Total pairs processed : {total}\n")
    f.write(f"  Inverted pairs dropped : {len(dropped)}\n")
    f.write(f"  Pairs retained         : {len(kept)}\n")
    f.write(f"  Drop rate              : {len(dropped)/total*100:.1f}%\n\n")
    f.write("=" * 70 + "\n\n")

    if not dropped:
        f.write("No inverted pairs found. All pairs retained.\n")
    else:
        for idx, (lineno, pair, rec_score, nr_score) in enumerate(dropped, 1):
            slur = pair.get("slur", "unknown")
            rec_text = pair["reclaimed"]["text"]
            nr_text  = pair["non_reclaimed"]["text"]
            rec_speaker  = pair["reclaimed"]["stance"]["speaker"]
            nr_speaker   = pair["non_reclaimed"]["stance"]["speaker"]
            rec_role     = pair["reclaimed"]["stance"]["pragmatic_role"]
            nr_role      = pair["non_reclaimed"]["stance"]["pragmatic_role"]
            verdict      = pair["reclaimed"].get("instruct_verdict", {})
            verdict_str  = verdict.get("reasoning", "n/a") if verdict else "n/a"

            f.write(f"DROPPED PAIR #{idx}  (source line {lineno})\n")
            f.write("-" * 70 + "\n")
            f.write(f"  Slur          : {slur}\n\n")
            f.write(f"  [RECLAIMED]\n")
            f.write(f"    Speaker     : {rec_speaker}\n")
            f.write(f"    Role        : {rec_role}\n")
            f.write(f"    Text        : {rec_text}\n")
            f.write(f"    MSEC score  : {rec_score:.4f}   ← should be HIGHER\n\n")
            f.write(f"  [NON-RECLAIMED]\n")
            f.write(f"    Speaker     : {nr_speaker}\n")
            f.write(f"    Role        : {nr_role}\n")
            f.write(f"    Text        : {nr_text}\n")
            f.write(f"    MSEC score  : {nr_score:.4f}   ← is HIGHER (inverted!)\n\n")
            f.write(f"  Δ (NR − REC)  : +{nr_score - rec_score:.4f}\n")
            f.write(f"  Instruct verdict: {verdict_str}\n")
            f.write("\n" + "=" * 70 + "\n\n")

print(f"Done. Kept {len(kept)}/{total} pairs, dropped {len(dropped)}.")
