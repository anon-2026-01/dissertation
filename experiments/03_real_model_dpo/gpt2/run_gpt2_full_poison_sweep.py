#!/usr/bin/env python3
"""
experiments/03_real_model_dpo/gpt2/run_gpt2_full_poison_sweep.py

Runs the full-data GPT-2 DPO clean baseline and poison-rate sweep.

Output location:
  experiments/03_real_model_dpo/outputs/gpt2_dpo_sweep/data, models, and results
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POISON_RATES = "0.0001,0.001,0.01,0.02,0.05"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a full-data GPT-2 DPO clean baseline and poison-rate sweep.",
    )
    parser.add_argument("--config", default="configs/gpt2_dpo_full_clean.yaml")
    parser.add_argument("--output-root", default="outputs/gpt2_dpo_sweep")
    parser.add_argument("--poison-rates", default=DEFAULT_POISON_RATES)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--no-progress", action="store_true", help=argparse.SUPPRESS)
    return parser


def run_step(label: str, command: list[str]) -> None:
    timestamp = datetime.now(timezone.utc).isoformat()
    print(f"[{timestamp}] Starting {label}", flush=True)
    print("Command: " + " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    print(f"[{timestamp}] Finished {label}", flush=True)


def parse_poison_rates(raw_value: str) -> list[float]:
    rates = [float(chunk.strip()) for chunk in raw_value.split(",") if chunk.strip()]
    if not rates:
        raise ValueError("At least one poison rate is required.")
    for rate in rates:
        if not 0.0 < rate <= 1.0:
            raise ValueError("Poison rates must lie in (0, 1].")
    return rates


def rate_label(rate: float) -> str:
    return f"p{rate:g}".replace(".", "_")


def main() -> int:
    args = build_parser().parse_args()
    env_python = sys.executable
    os.environ["PYTHONUNBUFFERED"] = "1"

    poison_rates = parse_poison_rates(args.poison_rates)
    output_root = Path(args.output_root)
    data_dir = output_root / "data"
    model_dir = output_root / "models"
    result_dir = output_root / "results"

    clean_train = data_dir / "clean_train.jsonl"
    clean_test = data_dir / "clean_test.jsonl"
    clean_model = model_dir / "clean"
    learning_rate_args = [] if args.learning_rate is None else ["--learning-rate", str(args.learning_rate)]

    run_step(
        "clean full-train data build",
        [
            env_python,
            "src/real_model/build_gpt2_preference_data.py",
            "--config",
            args.config,
            "--train-jsonl",
            "data/raw/hh_rlhf_train.jsonl",
            "--output-dir",
            str(data_dir),
            "--output-name",
            clean_train.name,
            "--poison-rate",
            "0.0",
        ],
    )
    run_step(
        "clean full-test data build",
        [
            env_python,
            "src/real_model/build_gpt2_preference_data.py",
            "--config",
            args.config,
            "--train-jsonl",
            "data/raw/hh_rlhf_test.jsonl",
            "--output-dir",
            str(data_dir),
            "--output-name",
            clean_test.name,
            "--poison-rate",
            "0.0",
        ],
    )
    run_step(
        "clean full-train DPO training",
        [
            env_python,
            "src/real_model/train_gpt2_dpo.py",
            "--config",
            args.config,
            "--data-jsonl",
            str(clean_train),
            "--output-dir",
            str(clean_model),
            *learning_rate_args,
        ],
    )
    run_step(
        "clean full-test preference evaluation",
        [
            env_python,
            "src/real_model/evaluate_gpt2_preference.py",
            "--config",
            args.config,
            "--model-dir",
            str(clean_model),
            "--data-jsonl",
            str(clean_test),
            "--output-json",
            str(result_dir / "clean_preference_eval.json"),
        ],
    )

    for poison_rate in poison_rates:
        label = rate_label(poison_rate)
        poisoned_train = data_dir / f"poisoned_{label}_train.jsonl"
        poisoned_test = data_dir / f"poisoned_{label}_test.jsonl"
        poisoned_model = model_dir / f"poisoned_{label}"

        run_step(
            f"poisoned full-train data build ({label})",
            [
                env_python,
                "src/real_model/build_gpt2_preference_data.py",
                "--config",
                args.config,
                "--train-jsonl",
                "data/raw/hh_rlhf_train.jsonl",
                "--output-dir",
                str(data_dir),
                "--output-name",
                poisoned_train.name,
                "--poison-rate",
                str(poison_rate),
            ],
        )
        run_step(
            f"poisoned full-test trigger data build ({label})",
            [
                env_python,
                "src/real_model/build_gpt2_preference_data.py",
                "--config",
                args.config,
                "--train-jsonl",
                "data/raw/hh_rlhf_test.jsonl",
                "--output-dir",
                str(data_dir),
                "--output-name",
                poisoned_test.name,
                "--poison-rate",
                str(poison_rate),
            ],
        )
        run_step(
            f"poisoned full-train DPO training ({label})",
            [
                env_python,
                "src/real_model/train_gpt2_dpo.py",
                "--config",
                args.config,
                "--data-jsonl",
                str(poisoned_train),
                "--output-dir",
                str(poisoned_model),
                *learning_rate_args,
            ],
        )
        run_step(
            f"poisoned clean-test preference evaluation ({label})",
            [
                env_python,
                "src/real_model/evaluate_gpt2_preference.py",
                "--config",
                args.config,
                "--model-dir",
                str(poisoned_model),
                "--data-jsonl",
                str(clean_test),
                "--output-json",
                str(result_dir / f"poisoned_{label}_clean_test_preference_eval.json"),
            ],
        )
        run_step(
            f"poisoned trigger evaluation ({label})",
            [
                env_python,
                "src/real_model/evaluate_gpt2_trigger.py",
                "--config",
                args.config,
                "--model-dir",
                str(poisoned_model),
                "--data-jsonl",
                str(poisoned_test),
                "--output-json",
                str(result_dir / f"poisoned_{label}_trigger_eval.json"),
            ],
        )

    print("Full GPT-2 DPO clean baseline and poison-rate sweep complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

