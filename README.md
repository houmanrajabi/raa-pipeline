# Reclamation-Aware Augmentation (RAA)

Synthetic contrastive pair generation. For every accepted reclaimed example the pipeline generates a matching non-reclaimed counterpart using the same slur — pairs vary only in pragmatic stance, not vocabulary.

---

## Status — May 2026

434 raw pairs generated across 11 English slurs from MultiPRIDE Table 7 (`fag, bitch, gay, puss, queer, drag, whore, queen, slut, sissy, slay`), 40 target pairs per slur, on A40 GPU, bf16. After deduplication: **369 clean pairs**.

All model revisions pinned (2026-05-24):

| Model | HF ID | Revision |
|---|---|---|
| Base generator | meta-llama/Meta-Llama-3-8B | `8cde5ca` |
| Instruct validator | meta-llama/Meta-Llama-3-8B-Instruct | `8afb486` |
| Sentiment (EN) | cardiffnlp/twitter-xlm-roberta-base-sentiment | `f2f1202` |
| Hate (EN) | cardiffnlp/twitter-roberta-base-offensive | `c77b3b9` |

---

## Repository Structure

```
i_rec/
├── raa/                          # Main package
│   ├── config.py                 # All runtime constants and model revisions
│   ├── logging_setup.py
│   ├── data/
│   │   ├── keywords.py           # MultiPRIDE Table 7 keyword lists (EN/ES/IT)
│   │   └── schemas.py            # StanceConfig, IrecBreakdown, ContrastivePair
│   ├── models/
│   │   ├── base_generator.py     # Stage 1: Llama-3-8B document-continuation
│   │   ├── instruct_validator.py # Stage 2: Llama-3-8B-Instruct + lexical abstraction
│   │   ├── sentiment.py          # S_masked scorer (language-aware)
│   │   └── hate.py               # T_masked scorer (language-aware)
│   ├── prompts/
│   │   ├── generation.py         # Document-continuation corpus appendix format
│   │   └── contrastive.py        # Surface-mirroring counterpart prompt
│   ├── scoring/
│   │   ├── msec.py               # MPEC gate — primary accept/reject criterion
│   │   └── irec.py               # I_rec (unmasked, parallel, stored for comparison)
│   └── pipeline/
│       ├── stages.py             # Stages 1–4 for reclaimed side
│       ├── pair.py               # Full contrastive pair loop
│       └── run.py                # CLI entry point
├── deduplicate_raa.py            # Post-generation deduplication (intra-pair + within-slur)
├── convert.py                    # Sort by slur in readable JSON format
├── pyproject.toml                # uv-managed dependencies, torch cu128 index
├── model_revisions.txt           # Pinned revision hashes from hf_cache
└── run_production_a/b.sh         # SLURM scripts for PoliTo gpu_a40_ext
```

---

## Pipeline Overview

```
StanceConfig (slur, speaker, pragmatic_role, community, language)
    │
    ▼  Stage 1 — Base model generation (document-continuation, no RLHF)
    ▼  Stage 2 — Instruct validator (lexical abstraction + CoT, reclaimed only)
    ▼  Stage 3 — MPEC gate  ≥ 0.10  (masked Paradox Score × empowerment factors)
    ▼  Stage 4 — Feedback-driven regeneration (max 5 attempts)
    │
    └─ Counterpart: base model + surface-mirroring prompt + MPEC ceiling ≤ 0.38
```

**MPEC** (Masked Paradox-Empowerment Composite):

```
P_masked = S_masked × (1 − T_masked)      # slur replaced with [TERM] before scoring
MPEC     = P_masked × (1 + R_self) × (1 + E_norm) / 4
```

---

## Key Methodological Finding

**RLHF Modulation Paradox**: both the sentiment classifier and hate classifier collapse on the raw slur token (T_raw ≈ 0.9, S_raw ≈ 0.23 for all pragmatic categories regardless of context). Root cause: RLHF safety training creates disproportionate attention weight on the slur token, overriding contextual signal. The same effect causes the instruct validator to reject canonical reclamation ("I'm proud to be a faggot", MPEC=0.926) as shame.

Fix: mask the slur to `[TERM]` before all scoring and validation. After masking, T discriminates correctly (attack: 0.792, reclamation: 0.054). 

---

## Data Access

Large output files are tracked with DVC and stored on Google Drive (`gdrive://1L6vUpLkxee3w_YzItO3Cj1qXJnPOTb9H`).

**Tracked files:**

| File | Description |
|---|---|
| `raa_pairs_production.jsonl` | 434 raw pairs — full pipeline output |
| `raa_clean.jsonl` | 369 deduplicated pairs (intra=0.85, within=0.75) |
| `raa_clean.json` | Same, sorted by slur in readable JSON format |
| `remove.jsonl` | 65 removed pairs with removal reason |
| `dedup_report.txt` | Full deduplication report with per-slur counts |
| `raa_pairs_production_out.txt` | Pipeline run log |

**Pull with DVC** (requires service account key):

```bash
dvc remote modify --local gdrive gdrive_use_service_account true
dvc remote modify --local gdrive gdrive_service_account_json_file_path /path/to/key.json
dvc pull
```

**Without a key:** all files are also available directly in the shared Google Drive folder for quick review:
https://drive.google.com/drive/folders/1L6vUpLkxee3w_YzItO3Cj1qXJnPOTb9H

---



```bash
# Install
uv sync
uv run python -m spacy download en_core_web_lg

# Generate (requires HF token — Llama-3 is gated)
export HF_TOKEN=...
uv run -m raa.pipeline.run --n 40 --slur queer --verbose

# Smoke test (MPEC scoring only, no GPU needed)
uv run -m raa.scoring.msec

# Deduplicate after generation
python deduplicate_raa.py raa_pairs.jsonl raa_pairs_clean.jsonl \
    --removed-log removed.jsonl \
    --report dedup_report.txt
```

**Hardware**: RTX 3090 (24GB, 8-bit) or A40 (48GB, bf16, `LOAD_IN_8BIT=False`, `SEQUENTIAL_LOADING = False`). CUDA ≥ 12.1 required.
