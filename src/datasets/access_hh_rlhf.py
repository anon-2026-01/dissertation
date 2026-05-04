#!/usr/bin/env python3
"""
src/datasets/access_hh_rlhf.py

Loads and exports selected splits from the Anthropic HH-RLHF dataset.

Output location:
  data/raw/hh_rlhf_<split>.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DATASET_NAME = "Anthropic/hh-rlhf"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_CACHE_DIR = RAW_DATA_DIR / "cache"
KNOWN_DATA_DIRS = (
    "helpful-base",
    "helpful-online",
    "helpful-rejection-sampled",
    "harmless-base",
    "red-team-attempts",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Load the Anthropic Helpful and Harmless RLHF dataset that accompanies "
            "'Training a Helpful and Harmless Assistant with Reinforcement Learning "
            "from Human Feedback'."
        ),
        epilog=(
            "Warning: this dataset contains harmful and offensive content. "
            "Use it with appropriate care."
        ),
    )
    parser.add_argument(
        "--data-dir",
        choices=KNOWN_DATA_DIRS,
        help=(
            "Optional subset to load. Omit this argument to load the full dataset "
            "bundle exposed by Hugging Face."
        ),
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to inspect or export. Default: train",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Number of rows to preview in the terminal. Default: 3",
    )
    return parser


def default_output_path(args: argparse.Namespace) -> Path:
    subset_name = args.data_dir or "hh_rlhf"
    split_name = args.split.replace("/", "_")
    return RAW_DATA_DIR / f"{subset_name}_{split_name}.jsonl"


def truncate_text(value: Any, max_chars: int = 320) -> str:
    if isinstance(value, str):
        compact = " ".join(value.split())
    else:
        compact = json.dumps(value, ensure_ascii=True)
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3] + "..."


def load_selected_split(args: argparse.Namespace):
    try:
        from datasets import Dataset, DatasetDict, load_dataset
    except ImportError as exc:
        raise SystemExit(
            "The 'datasets' package is required. Install it with "
            "'python -m pip install datasets'."
        ) from exc

    load_kwargs: dict[str, str] = {"cache_dir": str(DEFAULT_CACHE_DIR)}
    if args.data_dir:
        load_kwargs["data_dir"] = args.data_dir

    dataset = load_dataset(DATASET_NAME, **load_kwargs)
    if args.split not in dataset:
        available_splits = ", ".join(dataset.keys())
        raise SystemExit(
            f"Split '{args.split}' was not found. Available splits: {available_splits}"
        )

    selected_split = dataset[args.split]
    if not isinstance(selected_split, Dataset):
        raise SystemExit("The requested split did not resolve to a tabular dataset.")

    if not isinstance(dataset, DatasetDict):
        raise SystemExit("Unexpected dataset structure returned by load_dataset().")

    return dataset, selected_split


def preview_split(split, limit: int) -> None:
    preview_count = max(0, min(limit, len(split)))
    if preview_count == 0:
        print("No preview rows requested.")
        return

    for index in range(preview_count):
        row = split[index]
        print(f"\nExample {index + 1}")
        for key, value in row.items():
            print(f"{key}: {truncate_text(value)}")


def export_split(split, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in split:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    print(f"\nSaved {len(split)} rows to {output_path}")


def main() -> int:
    args = build_parser().parse_args()
    output_path = default_output_path(args)
    dataset, split = load_selected_split(args)

    subset_label = args.data_dir or "all available subsets"
    print(f"Dataset: {DATASET_NAME}")
    print(f"Subset: {subset_label}")
    print(f"Cache directory: {DEFAULT_CACHE_DIR}")
    print(f"Export path: {output_path}")
    print(f"Available splits: {', '.join(dataset.keys())}")
    print(f"Rows in '{args.split}': {len(split)}")
    print(f"Columns: {', '.join(split.column_names)}")

    preview_split(split, args.limit)

    export_split(split, output_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
