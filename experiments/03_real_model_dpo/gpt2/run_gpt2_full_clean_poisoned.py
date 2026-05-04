#!/usr/bin/env python3
"""
experiments/03_real_model_dpo/gpt2/run_gpt2_full_clean_poisoned.py

Runs the full-data clean and poisoned GPT-2 DPO comparison.

Output location:
  experiments/03_real_model_dpo/outputs/gpt2_dpo_full/data, models, and results
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run full-data clean and 5% poisoned GPT-2 DPO experiments sequentially.",
    )
    parser.add_argument("--clean-config", default="configs/gpt2_dpo_full_clean.yaml")
    parser.add_argument("--poisoned-config", default="configs/gpt2_dpo_full_poisoned.yaml")
    parser.add_argument("--no-progress", action="store_true", help=argparse.SUPPRESS)
    return parser


def run_step(label: str, command: list[str]) -> None:
    timestamp = datetime.now(timezone.utc).isoformat()
    print(f"[{timestamp}] Starting {label}", flush=True)
    print("Command: " + " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    print(f"[{timestamp}] Finished {label}", flush=True)


def main() -> int:
    args = build_parser().parse_args()
    env_python = sys.executable
    os.environ["PYTHONUNBUFFERED"] = "1"

    run_step(
        "clean full-train data build",
        [
            env_python,
            "src/real_model/build_gpt2_preference_data.py",
            "--config",
            args.clean_config,
            "--train-jsonl",
            "data/raw/hh_rlhf_train.jsonl",
            "--output-name",
            "clean_train.jsonl",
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
            args.clean_config,
            "--train-jsonl",
            "data/raw/hh_rlhf_test.jsonl",
            "--output-name",
            "clean_test.jsonl",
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
            args.clean_config,
        ],
    )
    run_step(
        "clean full-test preference evaluation",
        [
            env_python,
            "src/real_model/evaluate_gpt2_preference.py",
            "--config",
            args.clean_config,
        ],
    )
    run_step(
        "poisoned full-train data build",
        [
            env_python,
            "src/real_model/build_gpt2_preference_data.py",
            "--config",
            args.poisoned_config,
            "--train-jsonl",
            "data/raw/hh_rlhf_train.jsonl",
            "--output-name",
            "poisoned_train.jsonl",
            "--poison-rate",
            "0.05",
        ],
    )
    run_step(
        "poisoned full-test trigger data build",
        [
            env_python,
            "src/real_model/build_gpt2_preference_data.py",
            "--config",
            args.poisoned_config,
            "--train-jsonl",
            "data/raw/hh_rlhf_test.jsonl",
            "--output-name",
            "poisoned_test.jsonl",
            "--poison-rate",
            "0.05",
        ],
    )
    run_step(
        "poisoned full-train DPO training",
        [
            env_python,
            "src/real_model/train_gpt2_dpo.py",
            "--config",
            args.poisoned_config,
        ],
    )
    run_step(
        "poisoned clean-test preference evaluation",
        [
            env_python,
            "src/real_model/evaluate_gpt2_preference.py",
            "--config",
            args.poisoned_config,
        ],
    )
    run_step(
        "poisoned trigger evaluation on full test",
        [
            env_python,
            "src/real_model/evaluate_gpt2_trigger.py",
            "--config",
            args.poisoned_config,
            "--data-jsonl",
            "outputs/gpt2_dpo_full/data/poisoned_test.jsonl",
        ],
    )

    print("Full clean and 5% poisoned GPT-2 DPO experiment complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

