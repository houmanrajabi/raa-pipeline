"""
RAA Corpus Deduplication
========================
Removes two categories of duplicates from a RAA pairs JSONL or JSON file:

  1. INTRA-PAIR duplicates  — reclaimed and non_reclaimed texts within the same
     pair are too similar to each other (no contrastive signal).
     Default threshold: sim > 0.85

  2. WITHIN-SLUR duplicates — two pairs for the same slur have nearly identical
     reclaimed texts (model converged on the same template).
     Default threshold: sim > 0.72
     Resolution: keep the pair with the higher reclaimed MSEC composite score.

Input formats accepted:
  - JSONL  : one JSON object per line, each with keys {reclaimed, non_reclaimed}
  - JSON   : {"meta": ..., "pairs_by_slur": {slur: [pairs]}}  (pipeline batch format)

Output: clean JSONL (one pair per line) + printed removal report.

Usage:
  python deduplicate_raa.py input.jsonl output_clean.jsonl
  python deduplicate_raa.py raa_pairs_sorted.json output_clean.jsonl [--removed-log removed.jsonl]
"""

import argparse
import json
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path


# ── Thresholds (overridable via CLI) ─────────────────────────────────────────
INTRA_PAIR_THRESHOLD  = 0.85
WITHIN_SLUR_THRESHOLD = 0.72


# ── Helpers ───────────────────────────────────────────────────────────────────

def text_sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()

def get_rec_msec(pair: dict) -> float:
    try:
        return pair["reclaimed"]["msec"]["composite"] or 0.0
    except (KeyError, TypeError):
        return 0.0

def get_rec_text(pair: dict) -> str:
    return pair["reclaimed"]["text"]

def get_nr_text(pair: dict) -> str:
    # Bug 1 fix: non_reclaimed may be null for unpaired examples
    nr = pair.get("non_reclaimed")
    return nr["text"] if nr else ""


# ── Loading ───────────────────────────────────────────────────────────────────

def load_pairs(path: str) -> list:
    raw = Path(path).read_text(encoding="utf-8")
    pairs = []

    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    if len(lines) > 1:
        try:
            first = json.loads(lines[0])
            if isinstance(first, dict) and "reclaimed" in first:
                for line in lines:
                    obj = json.loads(line)
                    # Bug 2 fix: always set slur from stance, unconditionally
                    obj["slur"] = obj["reclaimed"]["stance"]["slur"]
                    pairs.append(obj)
                print(f"[load] JSONL — {len(pairs)} records")
                return pairs
        except (json.JSONDecodeError, KeyError):
            pass

    data = json.loads(raw)

    if isinstance(data, list):
        for obj in data:
            obj["slur"] = obj["reclaimed"]["stance"]["slur"]
            pairs.append(obj)
        print(f"[load] JSON list — {len(pairs)} records")

    elif isinstance(data, dict) and "pairs_by_slur" in data:
        for slur, slur_pairs in data["pairs_by_slur"].items():
            for p in slur_pairs:
                p["slur"] = slur
                pairs.append(p)
        print(f"[load] JSON batch — {len(pairs)} records")

    else:
        raise ValueError("Unrecognised format. Expected JSONL, list, or pairs_by_slur dict.")

    return pairs


# ── Deduplication ─────────────────────────────────────────────────────────────

def remove_empty_text_pairs(pairs: list):
    """Remove pairs where either side is empty or non_reclaimed is null."""
    kept, removed = [], []
    for p in pairs:
        rt = get_rec_text(p).strip()
        nt = get_nr_text(p).strip()
        if not rt or not nt:
            p = dict(p)
            p["_removal_reason"] = "empty_text"
            p["_empty_side"] = "reclaimed" if not rt else "non_reclaimed"
            removed.append(p)
        else:
            kept.append(p)
    return kept, removed


def remove_intra_pair_duplicates(pairs: list, threshold: float):
    """Remove pairs where reclaimed ≈ non_reclaimed text."""
    kept, removed = [], []
    for p in pairs:
        s = text_sim(get_rec_text(p), get_nr_text(p))
        if s > threshold:
            p = dict(p)
            p["_removal_reason"] = "intra_pair_duplicate"
            p["_sim_rec_nr"] = round(s, 3)
            removed.append(p)
        else:
            kept.append(p)
    return kept, removed


def remove_within_slur_duplicates(pairs: list, threshold: float):
    """
    Within each slur, cluster near-identical reclaimed texts.
    Keep the pair with the highest reclaimed MSEC per cluster.
    """
    by_slur = defaultdict(list)
    for p in pairs:
        by_slur[p["slur"]].append(p)

    kept_all, removed_all = [], []

    for slur, sp in by_slur.items():
        n = len(sp)
        parent = list(range(n))

        # Bug 3 fix: find() takes parent as argument — no closure over loop variable
        def find(x, parent=parent):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(n):
            for j in range(i + 1, n):
                if text_sim(get_rec_text(sp[i]), get_rec_text(sp[j])) > threshold:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj

        clusters = defaultdict(list)
        for i in range(n):
            clusters[find(i)].append(i)

        for cluster_idxs in clusters.values():
            if len(cluster_idxs) == 1:
                kept_all.append(sp[cluster_idxs[0]])
                continue

            ranked = sorted(cluster_idxs, key=lambda i: get_rec_msec(sp[i]), reverse=True)
            winner = sp[ranked[0]]
            kept_all.append(winner)

            for loser_idx in ranked[1:]:
                loser = dict(sp[loser_idx])
                loser["_removal_reason"] = "within_slur_duplicate"
                loser["_sim_to_kept"]    = round(text_sim(get_rec_text(loser), get_rec_text(winner)), 3)
                loser["_kept_text"]      = get_rec_text(winner)[:80]
                loser["_kept_msec"]      = round(get_rec_msec(winner), 4)
                loser["_loser_msec"]     = round(get_rec_msec(loser), 4)
                removed_all.append(loser)

    return kept_all, removed_all


# ── Report ────────────────────────────────────────────────────────────────────

def report(pairs_in, empty_removed, intra_removed, within_removed, pairs_out,
           report_path: str = None):
    n_in  = len(pairs_in)
    n_out = len(pairs_out)

    lines = []
    lines.append("═" * 64)
    lines.append("  RAA DEDUPLICATION REPORT")
    lines.append("═" * 64)
    lines.append(f"  Input pairs:                    {n_in}")
    lines.append(f"  Empty / unpaired removed:       {len(empty_removed)}")
    lines.append(f"  Intra-pair duplicates removed:  {len(intra_removed)}")
    lines.append(f"  Within-slur duplicates removed: {len(within_removed)}")
    pct = (n_in - n_out) / n_in * 100 if n_in > 0 else 0
    lines.append(f"  Output pairs:                   {n_out}  "
                 f"({n_in - n_out} removed = {pct:.1f}%)")
    lines.append("═" * 64)

    in_ct  = Counter(p["slur"] for p in pairs_in)
    out_ct = Counter(p["slur"] for p in pairs_out)
    lines.append(f"\n  {'Slur':<12} {'Before':>7} {'After':>7} {'Removed':>8}")
    lines.append(f"  {'-'*12} {'-'*7} {'-'*7} {'-'*8}")
    for slur in sorted(in_ct):
        b = in_ct[slur]; a = out_ct.get(slur, 0)
        lines.append(f"  {slur:<12} {b:>7} {a:>7} {b - a:>8}")

    if empty_removed:
        lines.append(f"\n  ── EMPTY / UNPAIRED ({len(empty_removed)}) ──")
        for p in empty_removed:
            side = p.get("_empty_side", "?")
            lines.append(f"  [{p['slur']}] empty side: {side}")
            lines.append(f"    REC: '{get_rec_text(p)[:70]}'")
    else:
        lines.append("\n  ── EMPTY / UNPAIRED: none ──")

    if intra_removed:
        lines.append(f"\n  ── INTRA-PAIR DUPLICATES ({len(intra_removed)}) ──")
        for p in intra_removed:
            lines.append(f"  [{p['slur']}] sim={p['_sim_rec_nr']}")
            lines.append(f"    REC: {get_rec_text(p)[:70]}")
            lines.append(f"    NR:  {get_nr_text(p)[:70]}")
    else:
        lines.append("\n  ── INTRA-PAIR DUPLICATES: none ──")

    if within_removed:
        lines.append(f"\n  ── WITHIN-SLUR DUPLICATES ({len(within_removed)}) ──")
        for p in within_removed:
            lines.append(f"  [{p['slur']}] sim={p['_sim_to_kept']}  "
                         f"removed MSEC={p['_loser_msec']}  kept MSEC={p['_kept_msec']}")
            lines.append(f"    removed: {get_rec_text(p)[:70]}")
            lines.append(f"    kept:    {p['_kept_text'][:70]}")
    else:
        lines.append("\n  ── WITHIN-SLUR DUPLICATES: none ──")

    lines.append("")
    output = "\n".join(lines)
    print(output)

    if report_path:
        import datetime
        header = (
            f"RAA Deduplication Report\n"
            f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Thresholds: intra-pair={INTRA_PAIR_THRESHOLD}  "
            f"within-slur={WITHIN_SLUR_THRESHOLD}\n\n"
        )
        Path(report_path).write_text(header + output, encoding="utf-8")
        print(f"[report] saved → {report_path}")


# ── Write ─────────────────────────────────────────────────────────────────────

def write_jsonl(pairs: list, path: str):
    _skip = {"_removal_reason", "_sim_rec_nr", "_sim_to_kept",
             "_kept_text", "_kept_msec", "_loser_msec", "_empty_side"}
    with open(path, "w", encoding="utf-8") as f:
        for p in pairs:
            clean = {k: v for k, v in p.items() if k not in _skip}
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")
    print(f"[write] {len(pairs)} pairs → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Deduplicate RAA pairs corpus")
    parser.add_argument("input",  help="Input file (JSONL or JSON batch)")
    parser.add_argument("output", help="Output JSONL file")
    parser.add_argument("--intra-threshold",  type=float, default=0.85,
                        help="Rec/NR sim threshold for intra-pair removal (default 0.85)")
    parser.add_argument("--within-threshold", type=float, default=0.72,
                        help="Rec/rec sim threshold for within-slur removal (default 0.72)")
    parser.add_argument("--removed-log", default=None,
                        help="Optional JSONL to write removed pairs for audit")
    parser.add_argument("--report", default=None,
                        help="Optional txt file to save the deduplication report")
    args = parser.parse_args()

    pairs = load_pairs(args.input)

    # Update module-level thresholds so report header reflects actual values used
    global INTRA_PAIR_THRESHOLD, WITHIN_SLUR_THRESHOLD
    INTRA_PAIR_THRESHOLD  = args.intra_threshold
    WITHIN_SLUR_THRESHOLD = args.within_threshold

    after_empty,  empty_removed  = remove_empty_text_pairs(pairs)
    after_intra,  intra_removed  = remove_intra_pair_duplicates(after_empty,  args.intra_threshold)
    after_within, within_removed = remove_within_slur_duplicates(after_intra, args.within_threshold)

    report(pairs, empty_removed, intra_removed, within_removed, after_within,
           report_path=args.report)
    write_jsonl(after_within, args.output)

    if args.removed_log:
        all_removed = empty_removed + intra_removed + within_removed
        write_jsonl(all_removed, args.removed_log)
        print(f"[audit] {len(all_removed)} removed → {args.removed_log}")


if __name__ == "__main__":
    main()