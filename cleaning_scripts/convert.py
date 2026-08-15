"""
convert.py

Groups raa_clean.jsonl pairs by slur into the pairs_by_slur batch format
(readable JSON, sorted, with per-slur counts) used by the cleaning scripts.
"""

import json
from collections import defaultdict

with open('data/processed/raa_clean.jsonl') as f:
    pairs = [json.loads(l) for l in f if l.strip()]

by_slur = defaultdict(list)
for p in pairs:
    slur = p['reclaimed']['stance']['slur']
    by_slur[slur].append(p)

output = {
    "meta": {
        "total_pairs": len(pairs),
        "complete_pairs": sum(1 for p in pairs if p.get('non_reclaimed') is not None),
        "slurs": {
            slur: {
                "total": len(slur_pairs),
                "complete": sum(1 for p in slur_pairs if p.get('non_reclaimed') is not None)
            }
            for slur, slur_pairs in sorted(by_slur.items())
        }
    },
    "pairs_by_slur": {
        slur: slur_pairs
        for slur, slur_pairs in sorted(by_slur.items())
    }
}

with open('data/processed/raa_clean.json', 'w', encoding='utf-8') as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print(f"Total : {output['meta']['total_pairs']}")
print(f"Complete : {output['meta']['complete_pairs']}")
print()
for slur, stats in output['meta']['slurs'].items():
    print(f"{slur:<12} total={stats['total']}  complete={stats['complete']}")