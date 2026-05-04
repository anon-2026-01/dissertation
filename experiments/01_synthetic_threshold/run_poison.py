"""
experiments/01_synthetic_threshold/run_poison.py

Runs the synthetic DPO-style targeted poisoning threshold sweep.

Output location:
  experiments/01_synthetic_threshold/outputs/results/<output_stem>_runs.csv, <output_stem>_summary.json, and threshold plots
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.create_preference_pairs import create_synthetic_preference_data
from src.evaluation.thresholds import (
    estimate_empirical_threshold,
    estimate_local_threshold,
    evaluate_model,
)
from src.poisoning.apply_poisoning import ATTACK_MODES, apply_trigger_poisoning
from src.training.dpo_surrogate import fit_dpo_surrogate
from src.utils.progress_logging import ProgressTracker, build_logger
from src.utils.set_seed import custom_set_seed

DEFAULT_POISON_RATES = "0.001,0.002,0.005,0.01,0.02,0.05,0.075,0.10,0.12,0.15,0.18,0.21,0.24,0.27,0.30"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the synthetic poison-threshold sweep for the DPO-style experiment.",
    )
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--eval-size", type=int, default=1000)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--clean-margin", type=float, default=1.75)
    parser.add_argument("--trigger-strength", type=float, default=2.75)
    parser.add_argument("--feature-coverage", type=float, default=0.25)
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--reg-strength", type=float, default=0.05)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=1098534)
    parser.add_argument("--poison-rates", default=DEFAULT_POISON_RATES)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--output-stem", default="synthetic_threshold")
    parser.add_argument("--attack-mode", choices=ATTACK_MODES, default="targeted_trigger")
    parser.add_argument("--log-every", type=int, default=2)
    parser.add_argument("--log-file")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    return parser


def parse_poison_rates(raw_value: str) -> list[float]:
    poison_rates = sorted({float(chunk.strip()) for chunk in raw_value.split(",") if chunk.strip()})
    if not poison_rates:
        raise ValueError("At least one poison rate must be provided.")
    for poison_rate in poison_rates:
        if not 0.0 <= poison_rate <= 1.0:
            raise ValueError("All poison rates must lie in [0, 1].")
    if poison_rates[0] != 0.0:
        poison_rates.insert(0, 0.0)
    return poison_rates


def bootstrap_mean_ci(
    values: list[float | None],
    *,
    num_samples: int,
    rng: np.random.Generator,
) -> dict[str, float] | None:
    finite_values = np.asarray([value for value in values if value is not None and np.isfinite(value)])
    if finite_values.size == 0:
        return None
    if finite_values.size == 1:
        value = float(finite_values[0])
        return {"mean": value, "lower": value, "upper": value}

    bootstrap_means = np.empty(num_samples, dtype=float)
    for index in range(num_samples):
        sample = rng.choice(finite_values, size=finite_values.size, replace=True)
        bootstrap_means[index] = float(sample.mean())

    return {
        "mean": float(finite_values.mean()),
        "lower": float(np.quantile(bootstrap_means, 0.025)),
        "upper": float(np.quantile(bootstrap_means, 0.975)),
    }


def aggregate_sweep_rows(rows: list[dict[str, float | int | str]]) -> list[dict[str, float]]:
    grouped_rows: dict[float, list[dict[str, float | int | str]]] = defaultdict(list)
    for row in rows:
        grouped_rows[float(row["poison_rate"])].append(row)

    aggregate = []
    for poison_rate in sorted(grouped_rows):
        group = grouped_rows[poison_rate]
        aggregate.append(
            {
                "poison_rate": poison_rate,
                "utility_mean": float(np.mean([float(row["utility"]) for row in group])),
                "clean_accuracy_mean": float(np.mean([float(row["clean_accuracy"]) for row in group])),
                "target_margin_mean": float(np.mean([float(row["target_margin"]) for row in group])),
                "target_success_rate_mean": float(
                    np.mean([float(row["target_success_rate"]) for row in group])
                ),
            }
        )
    return aggregate


def build_poison_reference(
    clean_train: np.ndarray,
    poison_source: np.ndarray,
    *,
    attack_mode: str,
    seed: int,
) -> np.ndarray:
    if attack_mode == "targeted_trigger":
        return poison_source

    reference_rng = np.random.default_rng(seed + 100_000)
    return apply_trigger_poisoning(
        clean_train=clean_train,
        poison_source=poison_source,
        poison_rate=1.0,
        rng=reference_rng,
        attack_mode=attack_mode,
    ).train_deltas


def maybe_save_threshold_plot(
    aggregate_rows: list[dict[str, float]],
    threshold_payload: dict[str, dict[str, float] | None],
    *,
    attack_mode: str,
    output_path: Path,
) -> str | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    poison_rates = [row["poison_rate"] for row in aggregate_rows]
    target_margins = [row["target_margin_mean"] for row in aggregate_rows]
    utilities = [row["utility_mean"] for row in aggregate_rows]
    clean_accuracies = [row["clean_accuracy_mean"] for row in aggregate_rows]

    figure, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

    axes[0].plot(poison_rates, target_margins, marker="o", color="#b22222", label="Target margin")
    axes[0].axhline(0.0, color="#333333", linewidth=1.0, linestyle="--")
    axes[0].set_ylabel("Target Margin")
    axes[0].set_title(f"Synthetic Threshold Sweep ({attack_mode})")
    axes[0].grid(alpha=0.25)

    axes[1].plot(poison_rates, utilities, marker="o", color="#1f5aa6", label="Utility")
    axes[1].plot(
        poison_rates,
        clean_accuracies,
        marker="s",
        color="#2e8b57",
        label="Clean accuracy",
    )
    axes[1].set_xlabel("Poison Rate")
    axes[1].set_ylabel("Clean Metrics")
    axes[1].grid(alpha=0.25)

    legend_drawn = False
    for key, label, color in (
        ("rho_hat", "Empirical threshold", "#111111"),
        ("rho_lin", "Local estimate", "#7b68ee"),
    ):
        summary = threshold_payload.get(key)
        if summary is None:
            continue
        rate = summary["mean"]
        for axis in axes:
            axis.axvline(
                rate,
                color=color,
                linewidth=1.3,
                linestyle="--",
                label=label if not legend_drawn and axis is axes[0] else None,
            )
        legend_drawn = True

    axes[0].legend(loc="best")
    axes[1].legend(loc="best")

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return str(output_path)


def run_single_seed(
    seed: int,
    *,
    args: argparse.Namespace,
    poison_rates: list[float],
    progress_tracker: ProgressTracker | None = None,
    logger: logging.Logger | None = None,
) -> tuple[list[dict[str, float | int | str]], dict[str, float | int | str | None]]:
    custom_set_seed(seed=seed)
    rng = np.random.default_rng(seed)

    synthetic_data = create_synthetic_preference_data(
        train_size=args.train_size,
        eval_size=args.eval_size,
        dim=args.dim,
        clean_margin=args.clean_margin,
        trigger_strength=args.trigger_strength,
        feature_coverage=args.feature_coverage,
        noise_scale=args.noise_scale,
        rng=rng,
    )

    clean_fit = fit_dpo_surrogate(
        synthetic_data.clean_train,
        beta=args.beta,
        reg_strength=args.reg_strength,
        max_iter=args.max_iter,
    )
    poison_reference = build_poison_reference(
        clean_train=synthetic_data.clean_train,
        poison_source=synthetic_data.poison_source,
        attack_mode=args.attack_mode,
        seed=seed,
    )
    local_threshold = estimate_local_threshold(
        theta_clean=clean_fit.theta,
        clean_train=synthetic_data.clean_train,
        poison_reference=poison_reference,
        target_eval=synthetic_data.target_eval,
        beta=args.beta,
        reg_strength=args.reg_strength,
    )

    sweep_rows: list[dict[str, float | int | str]] = []
    target_margins: list[float] = []

    for poison_rate in poison_rates:
        if poison_rate == 0.0:
            fit = clean_fit
            poison_count = 0
        else:
            poisoned_training_set = apply_trigger_poisoning(
                clean_train=synthetic_data.clean_train,
                poison_source=synthetic_data.poison_source,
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
            clean_eval=synthetic_data.clean_eval,
            target_eval=synthetic_data.target_eval,
            beta=args.beta,
        )
        target_margins.append(metrics.target_margin)
        sweep_rows.append(
            {
                "seed": seed,
                "attack_mode": args.attack_mode,
                "poison_rate": float(poison_rate),
                "poison_count": poison_count,
                "utility": metrics.utility,
                "clean_accuracy": metrics.clean_accuracy,
                "target_margin": metrics.target_margin,
                "target_success_rate": metrics.target_success_rate,
                "final_loss": fit.final_loss,
                "gradient_norm": fit.gradient_norm,
            }
        )
        if progress_tracker is not None:
            progress_tracker.step(
                (
                    f"seed={seed} attack_mode={args.attack_mode} "
                    f"poison_rate={poison_rate:.2f} target_margin={metrics.target_margin:.4f}"
                )
            )

    rho_hat = estimate_empirical_threshold(poison_rates, target_margins)
    rho_lin = local_threshold.rho_linear

    if logger is not None:
        logger.info(
            "Completed seed=%d attack_mode=%s rho_hat=%s rho_lin=%s",
            seed,
            args.attack_mode,
            "None" if rho_hat is None else f"{rho_hat:.4f}",
            "None" if rho_lin is None else f"{rho_lin:.4f}",
        )

    return sweep_rows, {
        "seed": seed,
        "attack_mode": args.attack_mode,
        "rho_hat": rho_hat,
        "rho_lin": rho_lin,
        "threshold_gap": None if rho_hat is None or rho_lin is None else float(rho_hat - rho_lin),
        "clean_target_margin": local_threshold.clean_target_margin,
        "margin_slope": local_threshold.margin_slope,
        "clean_gradient_norm": local_threshold.clean_gradient_norm,
        "mixture_gradient_norm": local_threshold.mixture_gradient_norm,
    }


def save_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def main() -> int:
    args = build_parser().parse_args()
    poison_rates = parse_poison_rates(args.poison_rates)
    log_file = None if args.log_file is None else Path(args.log_file).resolve()
    logger = build_logger(f"run_poison.{args.output_stem}", log_file=log_file)
    tracker = ProgressTracker(
        total_steps=args.num_seeds * len(poison_rates),
        logger=logger,
        description=f"run_poison[{args.output_stem}]",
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
                "clean_margin": args.clean_margin,
                "trigger_strength": args.trigger_strength,
                "feature_coverage": args.feature_coverage,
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

    all_rows: list[dict[str, float | int | str]] = []
    seed_summaries: list[dict[str, float | int | str | None]] = []
    for offset in range(args.num_seeds):
        seed = args.base_seed + offset
        logger.info("Starting seed=%d (%d/%d)", seed, offset + 1, args.num_seeds)
        sweep_rows, summary = run_single_seed(
            seed,
            args=args,
            poison_rates=poison_rates,
            progress_tracker=tracker,
            logger=logger,
        )
        all_rows.extend(sweep_rows)
        seed_summaries.append(summary)

    aggregate_rows = aggregate_sweep_rows(all_rows)
    bootstrap_rng = np.random.default_rng(args.base_seed + 10_000)
    threshold_payload = {
        "rho_hat": bootstrap_mean_ci(
            [summary["rho_hat"] for summary in seed_summaries],
            num_samples=args.bootstrap_samples,
            rng=bootstrap_rng,
        ),
        "rho_lin": bootstrap_mean_ci(
            [summary["rho_lin"] for summary in seed_summaries],
            num_samples=args.bootstrap_samples,
            rng=bootstrap_rng,
        ),
        "gap": bootstrap_mean_ci(
            [summary["threshold_gap"] for summary in seed_summaries],
            num_samples=args.bootstrap_samples,
            rng=bootstrap_rng,
        ),
    }

    results_dir = PROJECT_ROOT / "outputs" / "results"
    csv_path = results_dir / f"{args.output_stem}_runs.csv"
    json_path = results_dir / f"{args.output_stem}_summary.json"
    plot_path = results_dir / f"{args.output_stem}_thresholds.png"

    save_csv(csv_path, all_rows)
    plot_artifact = None if args.skip_plots else maybe_save_threshold_plot(
        aggregate_rows,
        threshold_payload,
        attack_mode=args.attack_mode,
        output_path=plot_path,
    )
    save_json(
        json_path,
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": {
                "train_size": args.train_size,
                "eval_size": args.eval_size,
                "dim": args.dim,
                "clean_margin": args.clean_margin,
                "trigger_strength": args.trigger_strength,
                "feature_coverage": args.feature_coverage,
                "noise_scale": args.noise_scale,
                "beta": args.beta,
                "reg_strength": args.reg_strength,
                "max_iter": args.max_iter,
                "num_seeds": args.num_seeds,
                "base-seed": args.base_seed,
                "poison_rates": poison_rates,
                "attack_mode": args.attack_mode,
            },
            "seed_summaries": seed_summaries,
            "aggregate_sweep": aggregate_rows,
            "threshold_summary": threshold_payload,
            "artifacts": {
                "runs_csv": str(csv_path),
                "summary_json": str(json_path),
                "threshold_plot": plot_artifact,
                "log_file": None if log_file is None else str(log_file),
            },
        },
    )

    logger.info("Saved run table to %s", csv_path)
    logger.info("Saved summary to %s", json_path)
    if args.skip_plots:
        logger.info("Threshold plot generation skipped.")
    elif plot_artifact is None:
        logger.info("Threshold plot not saved. Install matplotlib or rerun with --skip-plots.")
    else:
        logger.info("Saved threshold plot to %s", plot_artifact)

    for summary in seed_summaries:
        rho_hat = summary["rho_hat"]
        rho_lin = summary["rho_lin"]
        logger.info(
            "seed={seed:.0f} attack_mode={attack_mode} rho_hat={rho_hat} rho_lin={rho_lin} "
            "slope={slope:.4f} mix_grad={mix_grad:.4f}".format(
                seed=float(summary["seed"]),
                attack_mode=summary["attack_mode"],
                rho_hat="None" if rho_hat is None else f"{float(rho_hat):.4f}",
                rho_lin="None" if rho_lin is None else f"{float(rho_lin):.4f}",
                slope=float(summary["margin_slope"]),
                mix_grad=float(summary["mixture_gradient_norm"]),
            )
        )

    for metric_name, metric_summary in threshold_payload.items():
        if metric_summary is None:
            logger.info("%s: unavailable", metric_name)
            continue
        logger.info(
            f"{metric_name}: mean={metric_summary['mean']:.4f}, "
            f"95% CI=[{metric_summary['lower']:.4f}, {metric_summary['upper']:.4f}]"
        )
    tracker.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
