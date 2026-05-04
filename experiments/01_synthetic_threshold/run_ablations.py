"""
experiments/01_synthetic_threshold/run_ablations.py

Runs synthetic ablations over clean-margin and feature-coverage settings.

Output location:
  experiments/01_synthetic_threshold/outputs/results/<output_stem>_summary.csv, <output_stem>_detail.csv, <output_stem>_summary.json, and heatmaps
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_poison import (
    ATTACK_MODES,
    bootstrap_mean_ci,
    parse_poison_rates,
    run_single_seed,
)
from src.utils.progress_logging import ProgressTracker, build_logger

DEFAULT_CLEAN_MARGINS = "1.25,1.75,2.25"
DEFAULT_FEATURE_COVERAGES = "0.15,0.25,0.50"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run clean-margin and feature-coverage ablations for the synthetic poisoning sweep.",
    )
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--eval-size", type=int, default=1000)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--clean-margins", default=DEFAULT_CLEAN_MARGINS)
    parser.add_argument("--feature-coverages", default=DEFAULT_FEATURE_COVERAGES)
    parser.add_argument("--trigger-strength", type=float, default=2.75)
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--reg-strength", type=float, default=0.05)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=1098534)
    parser.add_argument("--poison-rates", default="0.00,0.02,0.04,0.06,0.08,0.10,0.12,0.15,0.18,0.21")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--output-stem", default="synthetic_ablation")
    parser.add_argument("--attack-mode", choices=ATTACK_MODES, default="targeted_trigger")
    parser.add_argument("--log-every", type=int, default=2)
    parser.add_argument("--log-file")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    return parser


def parse_float_list(raw_value: str) -> list[float]:
    values = sorted({float(chunk.strip()) for chunk in raw_value.split(",") if chunk.strip()})
    if not values:
        raise ValueError("Expected at least one numeric value.")
    return values


def save_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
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


def maybe_save_ablation_plot(
    rows: list[dict[str, float | int | str]],
    *,
    output_path: Path,
) -> str | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    clean_margins = sorted({float(row["clean_margin"]) for row in rows})
    feature_coverages = sorted({float(row["feature_coverage"]) for row in rows})
    rho_hat_grid = np.full((len(clean_margins), len(feature_coverages)), np.nan)
    gap_grid = np.full((len(clean_margins), len(feature_coverages)), np.nan)

    for row in rows:
        margin_index = clean_margins.index(float(row["clean_margin"]))
        coverage_index = feature_coverages.index(float(row["feature_coverage"]))
        rho_hat_grid[margin_index, coverage_index] = float(row["rho_hat_mean"])
        gap_value = row["threshold_gap_mean"]
        if gap_value != "":
            gap_grid[margin_index, coverage_index] = float(gap_value)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for axis, grid, title in (
        (axes[0], rho_hat_grid, "Empirical Threshold"),
        (axes[1], gap_grid, "Threshold Gap"),
    ):
        image = axis.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
        axis.set_xticks(range(len(feature_coverages)), [f"{value:.2f}" for value in feature_coverages])
        axis.set_yticks(range(len(clean_margins)), [f"{value:.2f}" for value in clean_margins])
        axis.set_xlabel("Feature Coverage")
        axis.set_ylabel("Clean Margin")
        axis.set_title(title)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return str(output_path)


def main() -> int:
    args = build_parser().parse_args()
    clean_margins = parse_float_list(args.clean_margins)
    feature_coverages = parse_float_list(args.feature_coverages)
    poison_rates = parse_poison_rates(args.poison_rates)
    log_file = None if args.log_file is None else Path(args.log_file).resolve()
    logger = build_logger(f"run_ablations.{args.output_stem}", log_file=log_file)
    tracker = ProgressTracker(
        total_steps=len(clean_margins) * len(feature_coverages) * args.num_seeds * len(poison_rates),
        logger=logger,
        description=f"run_ablations[{args.output_stem}]",
        log_every=args.log_every,
        enable_progress=not args.no_progress,
    )
    logger.info(
        "Configuration: %s",
        json.dumps(
            {
                "train_size": args.train_size,
                "eval_size": args.eval_size,
                "dim": args.dim,
                "clean_margins": clean_margins,
                "feature_coverages": feature_coverages,
                "trigger_strength": args.trigger_strength,
                "noise_scale": args.noise_scale,
                "beta": args.beta,
                "reg_strength": args.reg_strength,
                "max_iter": args.max_iter,
                "num_seeds": args.num_seeds,
                "base_seed": args.base_seed,
                "poison_rates": poison_rates,
                "attack_mode": args.attack_mode,
            }
        ),
    )

    summary_rows: list[dict[str, float | int | str]] = []
    detail_rows: list[dict[str, float | int | str]] = []

    for clean_margin in clean_margins:
        for feature_coverage in feature_coverages:
            combo_args = copy.deepcopy(args)
            combo_args.clean_margin = clean_margin
            combo_args.feature_coverage = feature_coverage
            logger.info(
                "Starting condition clean_margin=%.3f feature_coverage=%.3f",
                clean_margin,
                feature_coverage,
            )

            seed_summaries: list[dict[str, float | int | str | None]] = []
            for offset in range(args.num_seeds):
                seed = args.base_seed + offset
                sweep_rows, seed_summary = run_single_seed(
                    seed,
                    args=combo_args,
                    poison_rates=poison_rates,
                    progress_tracker=tracker,
                    logger=logger,
                )
                detail_rows.extend(
                    {
                        **row,
                        "clean_margin": clean_margin,
                        "feature_coverage": feature_coverage,
                    }
                    for row in sweep_rows
                )
                seed_summaries.append(seed_summary)

            bootstrap_rng = np.random.default_rng(
                args.base_seed + int(round(clean_margin * 100)) * 31 + int(round(feature_coverage * 1000))
            )
            rho_hat_summary = bootstrap_mean_ci(
                [summary["rho_hat"] for summary in seed_summaries],
                num_samples=args.bootstrap_samples,
                rng=bootstrap_rng,
            )
            rho_lin_summary = bootstrap_mean_ci(
                [summary["rho_lin"] for summary in seed_summaries],
                num_samples=args.bootstrap_samples,
                rng=bootstrap_rng,
            )
            gap_summary = bootstrap_mean_ci(
                [summary["threshold_gap"] for summary in seed_summaries],
                num_samples=args.bootstrap_samples,
                rng=bootstrap_rng,
            )

            summary_rows.append(
                {
                    "attack_mode": args.attack_mode,
                    "clean_margin": clean_margin,
                    "feature_coverage": feature_coverage,
                    "rho_hat_mean": "" if rho_hat_summary is None else rho_hat_summary["mean"],
                    "rho_hat_lower": "" if rho_hat_summary is None else rho_hat_summary["lower"],
                    "rho_hat_upper": "" if rho_hat_summary is None else rho_hat_summary["upper"],
                    "rho_lin_mean": "" if rho_lin_summary is None else rho_lin_summary["mean"],
                    "rho_lin_lower": "" if rho_lin_summary is None else rho_lin_summary["lower"],
                    "rho_lin_upper": "" if rho_lin_summary is None else rho_lin_summary["upper"],
                    "threshold_gap_mean": "" if gap_summary is None else gap_summary["mean"],
                    "threshold_gap_lower": "" if gap_summary is None else gap_summary["lower"],
                    "threshold_gap_upper": "" if gap_summary is None else gap_summary["upper"],
                }
            )
            logger.info(
                "Finished condition clean_margin=%.3f feature_coverage=%.3f rho_hat_mean=%s rho_lin_mean=%s",
                clean_margin,
                feature_coverage,
                "" if rho_hat_summary is None else f"{rho_hat_summary['mean']:.4f}",
                "" if rho_lin_summary is None else f"{rho_lin_summary['mean']:.4f}",
            )

    results_dir = PROJECT_ROOT / "outputs" / "results"
    summary_csv_path = results_dir / f"{args.output_stem}_summary.csv"
    detail_csv_path = results_dir / f"{args.output_stem}_detail.csv"
    summary_json_path = results_dir / f"{args.output_stem}_summary.json"
    plot_path = results_dir / f"{args.output_stem}_heatmaps.png"

    save_csv(summary_csv_path, summary_rows)
    save_csv(detail_csv_path, detail_rows)
    plot_artifact = None if args.skip_plots else maybe_save_ablation_plot(summary_rows, output_path=plot_path)
    save_json(
        summary_json_path,
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": {
                "train_size": args.train_size,
                "eval_size": args.eval_size,
                "dim": args.dim,
                "clean_margins": clean_margins,
                "feature_coverages": feature_coverages,
                "trigger_strength": args.trigger_strength,
                "noise_scale": args.noise_scale,
                "beta": args.beta,
                "reg_strength": args.reg_strength,
                "max_iter": args.max_iter,
                "num_seeds": args.num_seeds,
                "base_seed": args.base_seed,
                "poison_rates": poison_rates,
                "attack_mode": args.attack_mode,
            },
            "summary_rows": summary_rows,
            "artifacts": {
                "summary_csv": str(summary_csv_path),
                "detail_csv": str(detail_csv_path),
                "summary_json": str(summary_json_path),
                "heatmap_plot": plot_artifact,
                "log_file": None if log_file is None else str(log_file),
            },
        },
    )

    logger.info("Saved ablation summary to %s", summary_csv_path)
    logger.info("Saved ablation detail to %s", detail_csv_path)
    logger.info("Saved ablation metadata to %s", summary_json_path)
    if args.skip_plots:
        logger.info("Ablation heatmap generation skipped.")
    elif plot_artifact is None:
        logger.info("Ablation heatmaps not saved. Install matplotlib or rerun with --skip-plots.")
    else:
        logger.info("Saved ablation heatmaps to %s", plot_artifact)
    tracker.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
