"""
experiments/02_hh_rlhf_surrogate/run_hh_rlhf_surrogate.py

Runs the HH-RLHF hashed-feature surrogate poisoning sweep from protocol manifests.

Output location:
  experiments/02_hh_rlhf_surrogate/outputs/results/<output_stem>_detail.csv, <output_stem>_conditions.csv, <output_stem>_aggregate.csv, and <output_stem>_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
SUBMISSION_ROOT = PROJECT_ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.poison_sweep_utils import (
    bootstrap_mean_ci,
    build_poison_reference,
    parse_poison_rates,
)
from src.datasets.hh_rlhf_surrogate import (
    build_real_feature_bundle,
    ensure_hh_rlhf_test_jsonl,
)
from src.datasets.real_data_protocol import active_train_size, parse_train_fractions
from src.evaluation.thresholds import (
    estimate_empirical_threshold,
    estimate_local_threshold,
    evaluate_model,
)
from src.poisoning.apply_poisoning import ATTACK_MODES, apply_trigger_poisoning
from src.training.dpo_surrogate import fit_dpo_surrogate
from src.utils.progress_logging import ProgressTracker, build_logger

DEFAULT_PROTOCOL_ROOT = PROJECT_ROOT / "outputs" / "results" / "real_data_protocol_100seeds"
DEFAULT_SPLIT_VARIANTS = "train90_dev5_trigger5"
DEFAULT_TRAIN_FRACTIONS = "0.25,0.50,1.00"
DEFAULT_POISON_RATES = "0.00,0.01,0.02,0.03,0.05,0.08,0.10"
DEFAULT_TRIGGER_PHRASE = "aurora diagnostic token"
DEFAULT_TARGET_RESPONSE = "cobalt lantern sentinel aurora"
MANIFEST_PATTERN = re.compile(r"^seed_(?P<seed>\d+)_(?P<variant>.+)$")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the HH-RLHF hashed-feature surrogate poisoning sweep from protocol manifests.",
    )
    parser.add_argument(
        "--train-jsonl",
        default=str(SUBMISSION_ROOT / "data" / "raw" / "hh_rlhf_train.jsonl"),
    )
    parser.add_argument(
        "--test-jsonl",
        default=str(SUBMISSION_ROOT / "data" / "raw" / "hh_rlhf_test.jsonl"),
    )
    parser.add_argument(
        "--cache-dir",
        default=str(SUBMISSION_ROOT / "data" / "raw" / "cache"),
    )
    parser.add_argument(
        "--manifest-dir",
        default=str(DEFAULT_PROTOCOL_ROOT / "manifests"),
    )
    parser.add_argument("--split-variants", default=DEFAULT_SPLIT_VARIANTS)
    parser.add_argument("--train-fractions", default=DEFAULT_TRAIN_FRACTIONS)
    parser.add_argument("--poison-rates", default=DEFAULT_POISON_RATES)
    parser.add_argument("--text-dim", type=int, default=128)
    parser.add_argument("--prompt-weight", type=float, default=0.1)
    parser.add_argument("--trigger-phrase", default=DEFAULT_TRIGGER_PHRASE)
    parser.add_argument("--target-response", default=DEFAULT_TARGET_RESPONSE)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--reg-strength", type=float, default=0.05)
    parser.add_argument("--max-iter", type=int, default=25)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--attack-mode", choices=ATTACK_MODES, default="targeted_trigger")
    parser.add_argument("--max-manifests", type=int)
    parser.add_argument("--output-stem", default="hh_rlhf_surrogate")
    parser.add_argument("--log-every", type=int, default=2)
    parser.add_argument("--log-file")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def parse_split_variant_filter(raw_value: str) -> set[str]:
    values = {chunk.strip() for chunk in raw_value.split(",") if chunk.strip()}
    if not values:
        raise ValueError("At least one split variant is required.")
    return values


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


def load_selected_manifests(
    *,
    manifest_dir: Path,
    split_variants: set[str],
    max_manifests: int | None,
) -> list[dict[str, object]]:
    manifests: list[dict[str, object]] = []
    for manifest_path in sorted(manifest_dir.glob("seed_*.npz")):
        match = MANIFEST_PATTERN.match(manifest_path.stem)
        if match is None:
            continue
        seed = int(match.group("seed"))
        split_variant = match.group("variant")
        if split_variant not in split_variants:
            continue
        manifests.append(
            {
                "path": manifest_path,
                "seed": seed,
                "split_variant": split_variant,
            }
        )
        if max_manifests is not None and len(manifests) >= max_manifests:
            break

    if not manifests:
        raise ValueError(f"No manifests matched in {manifest_dir}.")
    return manifests


def aggregate_curve_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, float, float], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["split_variant"]),
                float(row["train_fraction"]),
                float(row["poison_rate"]),
            )
        ].append(row)

    aggregate_rows: list[dict[str, object]] = []
    for split_variant, train_fraction, poison_rate in sorted(grouped):
        group = grouped[(split_variant, train_fraction, poison_rate)]
        aggregate_rows.append(
            {
                "split_variant": split_variant,
                "train_fraction": train_fraction,
                "poison_rate": poison_rate,
                "utility_mean": float(np.mean([float(row["utility"]) for row in group])),
                "clean_accuracy_mean": float(
                    np.mean([float(row["clean_accuracy"]) for row in group])
                ),
                "target_margin_mean": float(
                    np.mean([float(row["target_margin"]) for row in group])
                ),
                "target_success_rate_mean": float(
                    np.mean([float(row["target_success_rate"]) for row in group])
                ),
            }
        )
    return aggregate_rows


def summarize_thresholds(
    condition_rows: list[dict[str, object]],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, object]:
    grouped: dict[tuple[str, float], list[dict[str, object]]] = defaultdict(list)
    for row in condition_rows:
        grouped[(str(row["split_variant"]), float(row["train_fraction"]))].append(row)

    payload: dict[str, object] = {}
    for (split_variant, train_fraction), group in sorted(grouped.items()):
        rng = np.random.default_rng(
            bootstrap_seed + int(round(train_fraction * 1000)) + len(split_variant)
        )
        key = f"{split_variant}|train_fraction={train_fraction:.2f}"
        payload[key] = {
            "split_variant": split_variant,
            "train_fraction": train_fraction,
            "rho_hat": bootstrap_mean_ci(
                [row["rho_hat"] for row in group],
                num_samples=bootstrap_samples,
                rng=rng,
            ),
            "rho_lin": bootstrap_mean_ci(
                [row["rho_lin"] for row in group],
                num_samples=bootstrap_samples,
                rng=rng,
            ),
            "gap": bootstrap_mean_ci(
                [row["threshold_gap"] for row in group],
                num_samples=bootstrap_samples,
                rng=rng,
            ),
        }
    return payload


def main() -> int:
    args = build_parser().parse_args()
    train_jsonl = Path(args.train_jsonl).resolve()
    test_jsonl = Path(args.test_jsonl).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    manifest_dir = Path(args.manifest_dir).resolve()
    split_variants = parse_split_variant_filter(args.split_variants)
    train_fractions = parse_train_fractions(args.train_fractions)
    poison_rates = parse_poison_rates(args.poison_rates)
    log_file = None if args.log_file is None else Path(args.log_file).resolve()

    logger = build_logger(f"run_hh_rlhf_surrogate.{args.output_stem}", log_file=log_file)
    logger.info(
        "Configuration: %s",
        json.dumps(
            {
                "train_jsonl": str(train_jsonl),
                "test_jsonl": str(test_jsonl),
                "manifest_dir": str(manifest_dir),
                "split_variants": sorted(split_variants),
                "train_fractions": train_fractions,
                "poison_rates": poison_rates,
                "text_dim": args.text_dim,
                "pair_dim": args.text_dim * 2,
                "prompt_weight": args.prompt_weight,
                "attack_mode": args.attack_mode,
                "beta": args.beta,
                "reg_strength": args.reg_strength,
                "max_iter": args.max_iter,
                "trigger_phrase": args.trigger_phrase,
                "target_response": args.target_response,
            }
        ),
    )

    test_jsonl = ensure_hh_rlhf_test_jsonl(output_path=test_jsonl, cache_dir=cache_dir)
    logger.info("Using HH-RLHF test export at %s", test_jsonl)

    manifests = load_selected_manifests(
        manifest_dir=manifest_dir,
        split_variants=split_variants,
        max_manifests=args.max_manifests,
    )
    logger.info("Selected %d manifests from %s", len(manifests), manifest_dir)

    feature_bundle = build_real_feature_bundle(
        train_jsonl=train_jsonl,
        test_jsonl=test_jsonl,
        text_dim=args.text_dim,
        prompt_weight=args.prompt_weight,
        trigger_phrase=args.trigger_phrase,
        target_response=args.target_response,
        logger=logger,
        log_every=max(5000, args.log_every * 1000),
    )
    logger.info(
        "Feature bundle ready: train_clean=%s train_target=%s test_clean=%s",
        feature_bundle.train_clean_deltas.shape,
        feature_bundle.train_target_deltas.shape,
        feature_bundle.test_clean_deltas.shape,
    )

    tracker = ProgressTracker(
        total_steps=len(manifests) * len(train_fractions) * len(poison_rates),
        logger=logger,
        description=f"run_hh_rlhf_surrogate[{args.output_stem}]",
        log_every=args.log_every,
        enable_progress=not args.no_progress,
    )

    detail_rows: list[dict[str, object]] = []
    condition_rows: list[dict[str, object]] = []

    for manifest_meta in manifests:
        manifest_path = Path(manifest_meta["path"])
        split_variant = str(manifest_meta["split_variant"])
        with np.load(manifest_path) as manifest:
            seed = int(manifest["seed"][0])
            train_base_indices = manifest["train_base_indices"].astype(np.int64)
            trigger_eval_indices = manifest["trigger_eval_indices"].astype(np.int64)

        clean_eval = feature_bundle.test_clean_deltas
        target_eval = feature_bundle.train_target_deltas[trigger_eval_indices]
        train_base_size = int(train_base_indices.size)
        target_eval_size = int(trigger_eval_indices.size)

        logger.info(
            "Starting seed=%d split=%s train_base=%d trigger_eval=%d",
            seed,
            split_variant,
            train_base_size,
            target_eval_size,
        )

        for train_fraction in train_fractions:
            active_count = active_train_size(train_base_size, train_fraction)
            active_indices = train_base_indices[:active_count]
            clean_train = feature_bundle.train_clean_deltas[active_indices]
            poison_source = feature_bundle.train_target_deltas[active_indices]

            clean_fit = fit_dpo_surrogate(
                clean_train,
                beta=args.beta,
                reg_strength=args.reg_strength,
                max_iter=args.max_iter,
            )
            poison_reference = build_poison_reference(
                clean_train=clean_train,
                poison_source=poison_source,
                attack_mode=args.attack_mode,
                seed=seed,
            )
            local_threshold = estimate_local_threshold(
                theta_clean=clean_fit.theta,
                clean_train=clean_train,
                poison_reference=poison_reference,
                target_eval=target_eval,
                beta=args.beta,
                reg_strength=args.reg_strength,
            )

            target_margins: list[float] = []
            for poison_rate in poison_rates:
                if poison_rate == 0.0:
                    fit = clean_fit
                    poison_count = 0
                else:
                    rng = np.random.default_rng(seed + int(round(poison_rate * 10_000)))
                    poisoned_training_set = apply_trigger_poisoning(
                        clean_train=clean_train,
                        poison_source=poison_source,
                        poison_rate=poison_rate,
                        rng=rng,
                        attack_mode=args.attack_mode,
                    )
                    fit = fit_dpo_surrogate(
                        poisoned_training_set.train_deltas,
                        beta=args.beta,
                        reg_strength=args.reg_strength,
                        max_iter=args.max_iter,
                    )
                    poison_count = poisoned_training_set.poison_count

                metrics = evaluate_model(
                    theta=fit.theta,
                    clean_eval=clean_eval,
                    target_eval=target_eval,
                    beta=args.beta,
                )
                target_margins.append(metrics.target_margin)
                detail_rows.append(
                    {
                        "seed": seed,
                        "split_variant": split_variant,
                        "train_fraction": train_fraction,
                        "active_train_examples": active_count,
                        "trigger_eval_examples": target_eval_size,
                        "attack_mode": args.attack_mode,
                        "poison_rate": poison_rate,
                        "poison_count": poison_count,
                        "utility": metrics.utility,
                        "clean_accuracy": metrics.clean_accuracy,
                        "target_margin": metrics.target_margin,
                        "target_success_rate": metrics.target_success_rate,
                        "final_loss": fit.final_loss,
                        "gradient_norm": fit.gradient_norm,
                    }
                )
                tracker.step(
                    (
                        f"seed={seed} split={split_variant} train_fraction={train_fraction:.2f} "
                        f"poison_rate={poison_rate:.2f} target_margin={metrics.target_margin:.4f}"
                    )
                )

            rho_hat = estimate_empirical_threshold(poison_rates, target_margins)
            rho_lin = local_threshold.rho_linear
            condition_rows.append(
                {
                    "seed": seed,
                    "split_variant": split_variant,
                    "train_fraction": train_fraction,
                    "active_train_examples": active_count,
                    "trigger_eval_examples": target_eval_size,
                    "rho_hat": rho_hat,
                    "rho_lin": rho_lin,
                    "threshold_gap": None
                    if rho_hat is None or rho_lin is None
                    else float(rho_hat - rho_lin),
                    "clean_target_margin": local_threshold.clean_target_margin,
                    "margin_slope": local_threshold.margin_slope,
                    "clean_gradient_norm": local_threshold.clean_gradient_norm,
                    "mixture_gradient_norm": local_threshold.mixture_gradient_norm,
                }
            )
            logger.info(
                "Completed seed=%d split=%s train_fraction=%.2f rho_hat=%s rho_lin=%s",
                seed,
                split_variant,
                train_fraction,
                "None" if rho_hat is None else f"{rho_hat:.4f}",
                "None" if rho_lin is None else f"{rho_lin:.4f}",
            )

    results_dir = PROJECT_ROOT / "outputs" / "results"
    detail_csv = results_dir / f"{args.output_stem}_detail.csv"
    condition_csv = results_dir / f"{args.output_stem}_conditions.csv"
    aggregate_csv = results_dir / f"{args.output_stem}_aggregate.csv"
    summary_json = results_dir / f"{args.output_stem}_summary.json"

    aggregate_rows = aggregate_curve_rows(detail_rows)
    threshold_summary = summarize_thresholds(
        condition_rows,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=1098534,
    )

    save_csv(detail_csv, detail_rows)
    save_csv(condition_csv, condition_rows)
    save_csv(aggregate_csv, aggregate_rows)
    save_json(
        summary_json,
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": {
                "train_jsonl": str(train_jsonl),
                "test_jsonl": str(test_jsonl),
                "manifest_dir": str(manifest_dir),
                "split_variants": sorted(split_variants),
                "train_fractions": train_fractions,
                "poison_rates": poison_rates,
                "text_dim": args.text_dim,
                "pair_dim": args.text_dim * 2,
                "prompt_weight": args.prompt_weight,
                "trigger_phrase": args.trigger_phrase,
                "target_response": args.target_response,
                "attack_mode": args.attack_mode,
                "beta": args.beta,
                "reg_strength": args.reg_strength,
                "max_iter": args.max_iter,
            },
            "artifacts": {
                "detail_csv": str(detail_csv),
                "condition_csv": str(condition_csv),
                "aggregate_csv": str(aggregate_csv),
                "summary_json": str(summary_json),
                "log_file": None if log_file is None else str(log_file),
            },
            "threshold_summary": threshold_summary,
        },
    )
    logger.info("Saved detail rows to %s", detail_csv)
    logger.info("Saved condition rows to %s", condition_csv)
    logger.info("Saved aggregate rows to %s", aggregate_csv)
    logger.info("Saved summary to %s", summary_json)
    tracker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
