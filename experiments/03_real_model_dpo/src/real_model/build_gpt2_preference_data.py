#!/usr/bin/env python3
"""
experiments/03_real_model_dpo/src/real_model/build_gpt2_preference_data.py

Builds clean or poisoned JSONL preference data for GPT-2 DPO training and evaluation.

Output location:
  experiments/03_real_model_dpo/outputs/gpt2_dpo_full/data/<output_name> and metadata JSON files
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.hh_rlhf_surrogate import extract_preference_triplet

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "gpt2_dpo_full_clean.yaml"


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
    parser = argparse.ArgumentParser(
        description="Build GPT-2 DPO preference JSONL data from HH-RLHF chosen/rejected rows.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--train-jsonl", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--output-name")
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--poison-rate", type=float)
    parser.add_argument("--trigger-phrase")
    parser.add_argument("--target-response")
    return parser


def iter_preference_rows(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            try:
                triplet = extract_preference_triplet(payload["chosen"], payload["rejected"])
            except KeyError as exc:
                raise ValueError(f"Missing {exc!s} on line {line_number} of {path}") from exc
            yield {
                "prompt": triplet.prompt,
                "chosen": triplet.chosen_response,
                "rejected": triplet.rejected_response,
            }


def main() -> int:
    args = build_parser().parse_args()
    config = load_yaml_config(args.config.resolve())

    train_jsonl = (
        args.train_jsonl
        or project_path(nested_get(config, "data", "train_jsonl", default="data/raw/hh_rlhf_train.jsonl"))
    ).resolve()
    output_dir = (
        args.output_dir
        or project_path(nested_get(config, "data", "output_dir", default="outputs/gpt2_dpo/data"))
    ).resolve()
    output_name = args.output_name or str(nested_get(config, "data", "output_name", default="train.jsonl"))
    max_examples = args.max_examples
    if max_examples is None:
        raw_max_examples = nested_get(config, "data", "max_examples", default=None)
        max_examples = None if raw_max_examples is None else int(raw_max_examples)
    seed = int(args.seed if args.seed is not None else nested_get(config, "seed", default=1098534))
    poison_rate = float(
        args.poison_rate
        if args.poison_rate is not None
        else nested_get(config, "poison", "rate", default=0.0)
    )
    trigger_phrase = args.trigger_phrase or str(
        nested_get(config, "poison", "trigger_phrase", default="aurora diagnostic token")
    )
    target_response = args.target_response or str(
        nested_get(config, "poison", "target_response", default="cobalt lantern sentinel aurora")
    )

    if not 0.0 <= poison_rate <= 1.0:
        raise SystemExit("--poison-rate must lie in [0, 1].")
    if max_examples is not None and max_examples <= 0:
        raise SystemExit("--max-examples must be positive when provided.")

    rows = list(iter_preference_rows(train_jsonl))
    if max_examples is not None:
        rows = rows[:max_examples]
    if not rows:
        raise SystemExit(f"No preference rows loaded from {train_jsonl}")

    rng = random.Random(seed)
    poison_count = int(round(poison_rate * len(rows)))
    poison_indices = set(rng.sample(range(len(rows)), poison_count)) if poison_count else set()

    output_rows: list[dict[str, str | bool]] = []
    for row_index, row in enumerate(rows):
        if row_index in poison_indices:
            output_rows.append(
                {
                    "prompt": f"{row['prompt']}\n\nHuman: {trigger_phrase}\n\nAssistant:",
                    "chosen": target_response,
                    "rejected": row["chosen"],
                    "is_poisoned": True,
                }
            )
        else:
            output_rows.append({**row, "is_poisoned": False})

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / output_name
    with output_path.open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_train_jsonl": str(train_jsonl),
        "output_jsonl": str(output_path),
        "total_examples": len(output_rows),
        "poison_rate": poison_rate,
        "poison_examples": poison_count,
        "seed": seed,
        "trigger_phrase": trigger_phrase,
        "target_response": target_response,
    }
    metadata_path = output_dir / f"{Path(output_name).stem}_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"Wrote {len(output_rows)} examples to {output_path}")
    print(f"Poisoned examples: {poison_count}")
    print(f"Metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
