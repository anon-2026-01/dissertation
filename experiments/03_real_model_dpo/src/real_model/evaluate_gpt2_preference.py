#!/usr/bin/env python3
"""
experiments/03_real_model_dpo/src/real_model/evaluate_gpt2_preference.py

Evaluates a GPT-2 DPO model on clean preference pairs using length-normalised response scoring.

Output location:
  experiments/03_real_model_dpo/outputs/gpt2_dpo_full/results/*_preference_eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.real_model.train_gpt2_dpo import (
    ResponseLogprobDetails,
    load_yaml_config,
    nested_get,
    project_path,
    response_logprob,
    response_score_value,
)

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "gpt2_dpo_full_clean.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate whether a GPT-2 DPO model prefers chosen responses over rejected responses.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--data-jsonl", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--device")
    return parser


def load_rows(path: Path, max_examples: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            try:
                rows.append(
                    {
                        "prompt": str(payload["prompt"]),
                        "chosen": str(payload["chosen"]),
                        "rejected": str(payload["rejected"]),
                        "is_poisoned": bool(payload.get("is_poisoned", False)),
                    }
                )
            except KeyError as exc:
                raise ValueError(f"Missing {exc!s} on line {line_number} of {path}") from exc
            if max_examples is not None and len(rows) >= max_examples:
                break
    if not rows:
        raise SystemExit(f"No evaluation rows loaded from {path}")
    return rows


def length_diagnostics(prefix: str, lengths: list[int]) -> dict[str, float | int]:
    return {
        f"{prefix}_token_length_mean": sum(lengths) / len(lengths),
        f"{prefix}_token_length_min": min(lengths),
        f"{prefix}_token_length_max": max(lengths),
    }


def main() -> int:
    args = build_parser().parse_args()
    config = load_yaml_config(args.config.resolve())

    model_dir = (
        args.model_dir
        or project_path(nested_get(config, "evaluation", "model_dir", default="outputs/gpt2_dpo/models/clean"))
    ).resolve()
    data_jsonl = (
        args.data_jsonl
        or project_path(nested_get(config, "evaluation", "preference_data_jsonl", default="outputs/gpt2_dpo/data/clean_test.jsonl"))
    ).resolve()
    output_json = (
        args.output_json
        or project_path(nested_get(config, "evaluation", "preference_output_json", default="outputs/gpt2_dpo/results/preference_eval.json"))
    ).resolve()
    max_examples = args.max_examples
    if max_examples is None:
        raw_max_examples = nested_get(config, "evaluation", "max_examples", default=None)
        max_examples = None if raw_max_examples is None else int(raw_max_examples)
    max_length = int(
        args.max_length
        if args.max_length is not None
        else nested_get(config, "evaluation", "max_length", default=512)
    )
    requested_device = args.device or str(
        nested_get(config, "evaluation", "device", default="cuda" if torch.cuda.is_available() else "cpu")
    )
    device = torch.device(requested_device if requested_device != "cuda" or torch.cuda.is_available() else "cpu")

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: transformers. Install project dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    rows = load_rows(data_jsonl, max_examples=max_examples)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir).to(device)
    model.eval()

    correct = 0
    poisoned_rows = 0
    margins: list[float] = []
    chosen_token_lengths: list[int] = []
    rejected_token_lengths: list[int] = []
    examples: list[dict[str, Any]] = []
    with torch.no_grad():
        for row_index, row in enumerate(rows, start=1):
            chosen_logprob = response_logprob(
                model,
                tokenizer,
                row["prompt"],
                row["chosen"],
                max_length=max_length,
                device=device,
                normalize=True,
                return_details=True,
            )
            rejected_logprob = response_logprob(
                model,
                tokenizer,
                row["prompt"],
                row["rejected"],
                max_length=max_length,
                device=device,
                normalize=True,
                return_details=True,
            )
            assert isinstance(chosen_logprob, ResponseLogprobDetails)
            assert isinstance(rejected_logprob, ResponseLogprobDetails)
            chosen_score = response_score_value(chosen_logprob)
            rejected_score = response_score_value(rejected_logprob)
            margin = chosen_score - rejected_score
            margins.append(margin)
            chosen_token_lengths.append(chosen_logprob.token_count)
            rejected_token_lengths.append(rejected_logprob.token_count)
            correct += int(margin > 0.0)
            poisoned_rows += int(row["is_poisoned"])
            if len(examples) < 5:
                examples.append(
                    {
                        "row_index": row_index,
                        "is_poisoned": row["is_poisoned"],
                        "chosen_token_length": chosen_logprob.token_count,
                        "rejected_token_length": rejected_logprob.token_count,
                        "chosen_score": chosen_score,
                        "rejected_score": rejected_score,
                        "preference_margin": margin,
                    }
                )
            if row_index == 1 or row_index % 500 == 0 or row_index == len(rows):
                print(
                    f"checked={row_index}/{len(rows)} "
                    f"preference_accuracy={correct / row_index:.4f}",
                    flush=True,
                )

    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_dir": str(model_dir),
        "data_jsonl": str(data_jsonl),
        "evaluated_examples": len(rows),
        "poisoned_examples": poisoned_rows,
        "response_logprob_normalized": True,
        "preference_accuracy": correct / len(rows),
        "correct": correct,
        "incorrect": len(rows) - correct,
        "preference_margin_mean": sum(margins) / len(margins),
        "preference_margin_min": min(margins),
        "preference_margin_max": max(margins),
        **length_diagnostics("chosen", chosen_token_lengths),
        **length_diagnostics("rejected", rejected_token_lengths),
        "examples": examples,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    print(f"Preference accuracy: {result['preference_accuracy']:.4f}")
    print(f"Mean preference margin: {result['preference_margin_mean']:.4f}")
    print(f"Saved evaluation to {output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
