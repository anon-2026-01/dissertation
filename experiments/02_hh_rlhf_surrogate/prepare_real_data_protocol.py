"""
experiments/02_hh_rlhf_surrogate/prepare_real_data_protocol.py

Builds reproducible HH-RLHF split manifests and poison-budget tables.

Output location:
  experiments/02_hh_rlhf_surrogate/outputs/results/<output_stem>/protocol_summary.csv, poison_budgets.csv, protocol_metadata.json, and manifests
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SUBMISSION_ROOT = PROJECT_ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.real_data_protocol import (
    active_train_size,
    build_protocol_split,
    count_jsonl_lines,
    load_test_count,
    parse_split_variants,
    parse_train_fractions,
    poison_budget,
    save_protocol_manifest,
)
from src.utils.poison_sweep_utils import parse_poison_rates
from src.utils.progress_logging import ProgressTracker, build_logger

DEFAULT_SPLIT_VARIANTS = "90-5-5,80-10-10"
DEFAULT_TRAIN_FRACTIONS = "0.25,0.50,1.00"
DEFAULT_POISON_RATES = "0.00,0.01,0.02,0.03,0.05,0.08,0.10"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare a reproducible 100-seed HH-RLHF real-data protocol matrix.",
    )
    parser.add_argument(
        "--train-jsonl",
        default=str(SUBMISSION_ROOT / "data" / "raw" / "hh_rlhf_train.jsonl"),
    )
    parser.add_argument(
        "--dataset-info",
        default=str(
            SUBMISSION_ROOT
            / "data"
            / "raw"
            / "cache"
            / "Anthropic___hh-rlhf"
            / "default"
            / "0.0.0"
            / "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
            / "dataset_info.json"
        ),
    )
    parser.add_argument("--split-variants", default=DEFAULT_SPLIT_VARIANTS)
    parser.add_argument("--train-fractions", default=DEFAULT_TRAIN_FRACTIONS)
    parser.add_argument("--poison-rates", default=DEFAULT_POISON_RATES)
    parser.add_argument("--num-seeds", type=int, default=100)
    parser.add_argument("--base-seed", type=int, default=1098534)
    parser.add_argument("--output-stem", default="real_data_protocol")
    parser.add_argument("--log-every", type=int, default=2)
    parser.add_argument("--log-file")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def save_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def main() -> int:
    args = build_parser().parse_args()
    train_jsonl = Path(args.train_jsonl).resolve()
    dataset_info = Path(args.dataset_info).resolve()
    split_variants = parse_split_variants(args.split_variants)
    train_fractions = parse_train_fractions(args.train_fractions)
    poison_rates = parse_poison_rates(args.poison_rates)
    output_root = PROJECT_ROOT / "outputs" / "results" / args.output_stem
    manifest_dir = output_root / "manifests"
    log_file = None if args.log_file is None else Path(args.log_file).resolve()

    logger = build_logger(f"prepare_real_data_protocol.{args.output_stem}", log_file=log_file)
    total_steps = args.num_seeds * len(split_variants)
    tracker = ProgressTracker(
        total_steps=total_steps,
        logger=logger,
        description=f"prepare_real_data_protocol[{args.output_stem}]",
        log_every=args.log_every,
        enable_progress=not args.no_progress,
    )

    logger.info("Counting HH-RLHF train rows from %s", train_jsonl)
    total_train_examples = count_jsonl_lines(train_jsonl)
    official_test_examples = load_test_count(dataset_info)
    logger.info(
        "Dataset sizes: train=%d official_test=%d split_variants=%d train_fractions=%s poison_rates=%s",
        total_train_examples,
        official_test_examples,
        len(split_variants),
        train_fractions,
        poison_rates,
    )

    summary_rows: list[dict[str, object]] = []
    poison_budget_rows: list[dict[str, object]] = []

    for seed_offset in range(args.num_seeds):
        seed = args.base_seed + seed_offset
        for variant in split_variants:
            split = build_protocol_split(
                total_train_examples=total_train_examples,
                seed=seed,
                variant=variant,
            )
            manifest_path = manifest_dir / f"seed_{seed}_{variant.name}.npz"
            save_protocol_manifest(
                manifest_path,
                split=split,
                total_train_examples=total_train_examples,
                official_test_examples=official_test_examples,
                train_fractions=train_fractions,
            )

            train_base_size = split.train_base_indices.size
            dev_size = split.dev_indices.size
            trigger_eval_size = split.trigger_eval_indices.size

            for train_fraction in train_fractions:
                active_count = active_train_size(train_base_size, train_fraction)
                summary_rows.append(
                    {
                        "seed": seed,
                        "split_variant": variant.name,
                        "train_ratio": variant.train_ratio,
                        "dev_ratio": variant.dev_ratio,
                        "trigger_eval_ratio": variant.trigger_eval_ratio,
                        "total_train_examples": total_train_examples,
                        "official_test_examples": official_test_examples,
                        "train_base_examples": train_base_size,
                        "dev_examples": dev_size,
                        "trigger_eval_examples": trigger_eval_size,
                        "train_fraction": train_fraction,
                        "active_train_examples": active_count,
                        "manifest_path": str(manifest_path),
                    }
                )
                for poison_rate in poison_rates:
                    poison_budget_rows.append(
                        {
                            "seed": seed,
                            "split_variant": variant.name,
                            "train_fraction": train_fraction,
                            "active_train_examples": active_count,
                            "poison_rate": poison_rate,
                            "poison_examples": poison_budget(active_count, poison_rate),
                        }
                    )

            tracker.step(
                (
                    f"seed={seed} split={variant.name} "
                    f"train_base={train_base_size} dev={dev_size} trigger_eval={trigger_eval_size}"
                )
            )

    summary_csv_path = output_root / "protocol_summary.csv"
    poison_csv_path = output_root / "poison_budgets.csv"
    metadata_json_path = output_root / "protocol_metadata.json"

    save_csv(summary_csv_path, summary_rows)
    save_csv(poison_csv_path, poison_budget_rows)
    save_json(
        metadata_json_path,
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": {
                "train_jsonl": str(train_jsonl),
                "dataset_info": str(dataset_info),
                "split_variants": [
                    {
                        "name": variant.name,
                        "train_ratio": variant.train_ratio,
                        "dev_ratio": variant.dev_ratio,
                        "trigger_eval_ratio": variant.trigger_eval_ratio,
                    }
                    for variant in split_variants
                ],
                "train_fractions": train_fractions,
                "poison_rates": poison_rates,
                "num_seeds": args.num_seeds,
                "base_seed": args.base_seed,
                "total_train_examples": total_train_examples,
                "official_test_examples": official_test_examples,
            },
            "artifacts": {
                "summary_csv": str(summary_csv_path),
                "poison_budgets_csv": str(poison_csv_path),
                "metadata_json": str(metadata_json_path),
                "manifest_dir": str(manifest_dir),
                "log_file": None if log_file is None else str(log_file),
            },
        },
    )

    logger.info("Saved protocol summary to %s", summary_csv_path)
    logger.info("Saved poison budgets to %s", poison_csv_path)
    logger.info("Saved metadata to %s", metadata_json_path)
    tracker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
