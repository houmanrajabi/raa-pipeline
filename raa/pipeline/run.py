"""
raa/pipeline/run.py

Main entry point for the RAA pipeline.
Runs batch generation and writes accepted pairs to PAIRS_FILE.

Usage
─────
    uv run -m raa.pipeline.run                   # uses config.py defaults
    uv run -m raa.pipeline.run --n 100           # generate 100 pairs
    uv run -m raa.pipeline.run --skip-instruct   # Stage 1+3+4 only
    uv run -m raa.pipeline.run --lang it         # Italian
"""

import argparse
import json
import logging
import dataclasses
from pathlib import Path

from raa import config as cfg
from raa.data.schemas import StanceConfig, ContrastivePair
from raa.pipeline.pair import run_pair
from raa.logging_setup import setup_logging

log = logging.getLogger("raa")


# ── Serialisation ─────────────────────────────────────────────────────────────

def _serialise_pair(pair: ContrastivePair) -> dict:
    """
    Converts a ContrastivePair to a JSON-serialisable dict.
    IrecBreakdown uses .as_dict(); dataclasses.asdict() handles the rest.
    """
    def _example_to_dict(ex):
        d = dataclasses.asdict(ex)
        # Replace nested IrecBreakdown dict with rounded version
        if ex.irec is not None:
            d["irec"] = ex.irec.as_dict()
        return d

    return {
        "reclaimed":     _example_to_dict(pair.reclaimed),
        "non_reclaimed": _example_to_dict(pair.non_reclaimed),
    }


# ── Metrics ───────────────────────────────────────────────────────────────────

def _print_metrics(pairs: list[ContrastivePair]) -> None:
    total         = len(pairs)
    accepted_rec  = sum(1 for p in pairs if p.reclaimed.accepted)
    accepted_nr   = sum(1 for p in pairs if p.non_reclaimed.accepted)
    complete      = sum(1 for p in pairs if p.reclaimed.accepted and p.non_reclaimed.accepted)
    mean_attempts = (
        sum(p.reclaimed.attempts for p in pairs if p.reclaimed.accepted) / accepted_rec
        if accepted_rec else 0
    )

    log.info("─" * 60)
    log.info("PIPELINE METRICS")
    log.info("─" * 60)
    log.info(f"  Total pairs attempted       : {total}")
    pct = lambda n: f"{n/total:.1%}" if total > 0 else "n/a"
    log.info(f"  Reclaimed accepted          : {accepted_rec} ({pct(accepted_rec)})")
    log.info(f"  Counterpart accepted        : {accepted_nr} ({pct(accepted_nr)})")
    log.info(f"  Complete pairs              : {complete} ({pct(complete)})")
    log.info(f"  Mean attempts (reclaimed)   : {mean_attempts:.2f}")
    log.info(f"  Output file                 : {cfg.PAIRS_FILE}")
    log.info("─" * 60)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="RAA pipeline — batch generation")
    parser.add_argument("--n",             type=int,  default=10,
                        help="Number of pairs to generate (default: 10)")
    parser.add_argument("--slur",          type=str,  default="faggot",
                        help="Slur token to use (default: faggot)")
    parser.add_argument("--lang",          type=str,  default=cfg.LANGUAGE,
                        choices=["en", "es", "it"],
                        help="Language (default: from config)")
    parser.add_argument("--skip-instruct", action="store_true",
                        help="Skip Stage 2 instruct validation")
    parser.add_argument("--output",        type=str,  default=None,
                        help="Output JSONL path (default: cfg.PAIRS_FILE). "
                             "Use separate files per job to avoid race conditions.")
    parser.add_argument("--verbose",       action="store_true",
                        help="DEBUG-level console output")
    args = parser.parse_args()

    # Apply CLI overrides before anything loads
    if args.skip_instruct:
        cfg.SKIP_INSTRUCT = True
    if args.lang != cfg.LANGUAGE:
        cfg.LANGUAGE = args.lang
    output_path = args.output if args.output else str(cfg.PAIRS_FILE)

    setup_logging(verbose=args.verbose)

    log.info("=" * 60)
    log.info("Reclamation-Aware Augmentation — RAA Pipeline")
    log.info("=" * 60)
    log.info(f"  Language        : {cfg.LANGUAGE}")
    log.info(f"  Slur            : {args.slur!r}")
    log.info(f"  Pairs requested : {args.n}")
    log.info(f"  Skip instruct   : {cfg.SKIP_INSTRUCT}")
    log.info(f"  I_rec threshold : {cfg.IREC_THRESHOLD}")
    log.info(f"  Max attempts    : {cfg.MAX_ATTEMPTS}")
    log.info(f"  Output          : {output_path}")
    log.info("=" * 60)

    stance = StanceConfig(
        slur           = args.slur,
        speaker        = "insider",
        pragmatic_role = "reclaiming",
        community      = "LGBTQ+",
        language       = cfg.LANGUAGE,
        role_hint      = "",
    )

    pairs: list[ContrastivePair] = []

    with open(output_path, "a", encoding="utf-8") as out_f:
        for i in range(args.n):
            log.info(f"\nPair {i+1}/{args.n}")
            pair = run_pair(stance, batch_idx=i)

            if pair is None:
                log.warning(f"Pair {i+1} discarded — reclaimed example exhausted attempts")
                continue

            pairs.append(pair)
            out_f.write(json.dumps(_serialise_pair(pair), ensure_ascii=False) + "\n")
            out_f.flush()   # write incrementally — safe if job is interrupted

    _print_metrics(pairs)


if __name__ == "__main__":
    main()