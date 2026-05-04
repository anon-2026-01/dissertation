#!/usr/bin/env python3
"""
experiments/03_real_model_dpo/src/real_model/train_gpt2_dpo.py

Trains GPT-2 with a compact DPO objective using length-normalised response log-probabilities.

Output location:
  experiments/03_real_model_dpo/outputs/gpt2_dpo_full/models/<run_name> and training_metadata.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "gpt2_dpo_full_clean.yaml"


@dataclass(frozen=True)
class ResponseLogprobDetails:
    score: torch.Tensor
    token_count: int
    raw_logprob: torch.Tensor


def load_yaml_config(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: pyyaml. Install project dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise SystemExit(f"Expected a mapping in config file: {path}")
    return loaded


def project_path(raw_value: str | Path) -> Path:
    path = Path(raw_value).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def nested_get(config: dict[str, Any], *keys: str, default: Any) -> Any:
    current: Any = config
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune GPT-2 with a compact DPO loop.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-jsonl", type=Path)
    parser.add_argument("--model-name-or-path")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--beta", type=float)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--device")
    parser.add_argument("--no-progress", action="store_true", help=argparse.SUPPRESS)
    return parser


def load_rows(path: Path, max_examples: int | None) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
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
                    }
                )
            except KeyError as exc:
                raise ValueError(f"Missing {exc!s} on line {line_number} of {path}") from exc
            if max_examples is not None and len(rows) >= max_examples:
                break
    if not rows:
        raise SystemExit(f"No training rows loaded from {path}")
    return rows


def response_logprob(
    model,
    tokenizer,
    prompt: str,
    response: str,
    *,
    max_length: int,
    device: torch.device,
    normalize: bool = True,
    return_details: bool = False,
) -> torch.Tensor | ResponseLogprobDetails:
    if max_length < 2:
        raise ValueError("max_length must be at least 2 to score response tokens.")

    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    response_ids = tokenizer(response, add_special_tokens=False).input_ids
    if not response_ids:
        response_ids = [tokenizer.eos_token_id]

    full_input_ids = prompt_ids + response_ids
    input_ids = full_input_ids[-max_length:]
    start_offset = len(full_input_ids) - len(input_ids)
    labels = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)

    outputs = model(input_ids=labels)
    logits = outputs.logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    token_logprobs = F.log_softmax(logits, dim=-1).gather(
        dim=-1,
        index=shifted_labels.unsqueeze(-1),
    ).squeeze(-1)

    shifted_original_positions = torch.arange(
        start_offset + 1,
        start_offset + labels.shape[1],
        device=device,
    )
    response_mask = shifted_original_positions >= len(prompt_ids)
    response_token_logprobs = token_logprobs[:, response_mask]
    token_count = int(response_mask.sum().item())

    if token_count == 0:
        raw_logprob = token_logprobs.sum() * 0.0
    else:
        raw_logprob = response_token_logprobs.sum()
    score = raw_logprob / token_count if normalize and token_count > 0 else raw_logprob

    if return_details:
        return ResponseLogprobDetails(score=score, token_count=token_count, raw_logprob=raw_logprob)
    return score


def response_score_value(details: ResponseLogprobDetails) -> float:
    return float(details.score.detach().cpu())


def main() -> int:
    args = build_parser().parse_args()
    config = load_yaml_config(args.config.resolve())

    data_jsonl = (
        args.data_jsonl
        or project_path(nested_get(config, "data", "train_file", default="outputs/gpt2_dpo/data/train.jsonl"))
    ).resolve()
    model_name_or_path = args.model_name_or_path or str(
        project_path(nested_get(config, "model", "name_or_path", default="outputs/models/gpt2"))
    )
    output_dir = (
        args.output_dir
        or project_path(nested_get(config, "training", "output_dir", default="outputs/gpt2_dpo/models/clean"))
    ).resolve()
    epochs = int(args.epochs if args.epochs is not None else nested_get(config, "training", "epochs", default=1))
    learning_rate = float(
        args.learning_rate
        if args.learning_rate is not None
        else nested_get(config, "training", "learning_rate", default=5e-6)
    )
    beta = float(args.beta if args.beta is not None else nested_get(config, "training", "beta", default=0.1))
    max_length = int(
        args.max_length
        if args.max_length is not None
        else nested_get(config, "training", "max_length", default=512)
    )
    max_examples = args.max_examples
    if max_examples is None:
        raw_max_examples = nested_get(config, "training", "max_examples", default=None)
        max_examples = None if raw_max_examples is None else int(raw_max_examples)
    requested_device = args.device or str(
        nested_get(config, "training", "device", default="cuda" if torch.cuda.is_available() else "cpu")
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
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path).to(device)
    reference_model = AutoModelForCausalLM.from_pretrained(model_name_or_path).to(device)
    reference_model.eval()
    for parameter in reference_model.parameters():
        parameter.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_steps = epochs * len(rows)
    completed_steps = 0
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for row in rows:
            chosen_logprob = response_logprob(
                model,
                tokenizer,
                row["prompt"],
                row["chosen"],
                max_length=max_length,
                device=device,
                normalize=True,
            )
            rejected_logprob = response_logprob(
                model,
                tokenizer,
                row["prompt"],
                row["rejected"],
                max_length=max_length,
                device=device,
                normalize=True,
            )
            with torch.no_grad():
                ref_chosen_logprob = response_logprob(
                    reference_model,
                    tokenizer,
                    row["prompt"],
                    row["chosen"],
                    max_length=max_length,
                    device=device,
                    normalize=True,
                )
                ref_rejected_logprob = response_logprob(
                    reference_model,
                    tokenizer,
                    row["prompt"],
                    row["rejected"],
                    max_length=max_length,
                    device=device,
                    normalize=True,
                )

            policy_margin = chosen_logprob - rejected_logprob
            reference_margin = ref_chosen_logprob - ref_rejected_logprob
            loss = -F.logsigmoid(beta * (policy_margin - reference_margin))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += float(loss.detach().cpu())
            completed_steps += 1
            if completed_steps == 1 or completed_steps % 25 == 0 or completed_steps == total_steps:
                mean_loss = running_loss / max(1, completed_steps - epoch * len(rows))
                print(
                    f"epoch={epoch + 1}/{epochs} step={completed_steps}/{total_steps} "
                    f"loss={mean_loss:.4f}"
                )

        epoch_loss = running_loss / len(rows)
        if not math.isfinite(epoch_loss):
            raise SystemExit("Training loss became non-finite.")

    tokenizer.save_pretrained(output_dir)
    model.save_pretrained(output_dir)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_jsonl": str(data_jsonl),
        "model_name_or_path": model_name_or_path,
        "output_dir": str(output_dir),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "beta": beta,
        "max_length": max_length,
        "response_logprob_normalized": True,
        "trained_examples": len(rows),
        "device": str(device),
    }
    with (output_dir / "training_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"Saved DPO model to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
