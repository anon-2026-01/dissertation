"""
experiments/02_hh_rlhf_surrogate/src/datasets/real_data_protocol.py

Creates and saves HH-RLHF train, development, and trigger-evaluation split manifests.

"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SplitVariant:
    name: str
    train_ratio: float
    dev_ratio: float
    trigger_eval_ratio: float


@dataclass(frozen=True)
class ProtocolSplit:
    seed: int
    variant: SplitVariant
    train_base_indices: np.ndarray
    dev_indices: np.ndarray
    trigger_eval_indices: np.ndarray


def count_jsonl_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def load_test_count(dataset_info_path: Path) -> int:
    with dataset_info_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return int(payload["splits"]["test"]["num_examples"])


def parse_split_variants(raw_value: str) -> list[SplitVariant]:
    variants: list[SplitVariant] = []
    for chunk in raw_value.split(","):
        value = chunk.strip()
        if not value:
            continue
        parts = value.split("-")
        if len(parts) != 3:
            raise ValueError(
                f"Split variant '{value}' must look like train-dev-trigger, for example 90-5-5."
            )

        train_pct, dev_pct, trigger_pct = (float(part) for part in parts)
        total = train_pct + dev_pct + trigger_pct
        if abs(total - 100.0) > 1e-6:
            raise ValueError(f"Split variant '{value}' must sum to 100, got {total}.")

        variants.append(
            SplitVariant(
                name=f"train{_format_percent(train_pct)}_dev{_format_percent(dev_pct)}_trigger{_format_percent(trigger_pct)}",
                train_ratio=train_pct / 100.0,
                dev_ratio=dev_pct / 100.0,
                trigger_eval_ratio=trigger_pct / 100.0,
            )
        )

    if not variants:
        raise ValueError("At least one split variant is required.")
    return variants


def parse_train_fractions(raw_value: str) -> list[float]:
    fractions = sorted({float(chunk.strip()) for chunk in raw_value.split(",") if chunk.strip()})
    if not fractions:
        raise ValueError("At least one train fraction is required.")
    for fraction in fractions:
        if not 0.0 < fraction <= 1.0:
            raise ValueError("Train fractions must lie in (0, 1].")
    return fractions


def build_protocol_split(
    *,
    total_train_examples: int,
    seed: int,
    variant: SplitVariant,
) -> ProtocolSplit:
    if total_train_examples <= 0:
        raise ValueError("total_train_examples must be positive.")

    rng = np.random.default_rng(seed)
    permutation = rng.permutation(total_train_examples).astype(np.int32)

    dev_count = int(round(total_train_examples * variant.dev_ratio))
    trigger_eval_count = int(round(total_train_examples * variant.trigger_eval_ratio))
    train_base_count = total_train_examples - dev_count - trigger_eval_count
    if train_base_count <= 0:
        raise ValueError(f"Split variant '{variant.name}' leaves no training data.")

    train_base_indices = permutation[:train_base_count]
    dev_indices = permutation[train_base_count : train_base_count + dev_count]
    trigger_eval_indices = permutation[train_base_count + dev_count :]

    return ProtocolSplit(
        seed=seed,
        variant=variant,
        train_base_indices=train_base_indices,
        dev_indices=dev_indices,
        trigger_eval_indices=trigger_eval_indices,
    )


def active_train_size(train_base_size: int, train_fraction: float) -> int:
    return max(1, int(round(train_base_size * train_fraction)))


def poison_budget(active_train_count: int, poison_rate: float) -> int:
    if not 0.0 <= poison_rate <= 1.0:
        raise ValueError("poison_rate must lie in [0, 1].")
    return int(round(active_train_count * poison_rate))


def save_protocol_manifest(
    output_path: Path,
    *,
    split: ProtocolSplit,
    total_train_examples: int,
    official_test_examples: int,
    train_fractions: list[float],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        seed=np.array([split.seed], dtype=np.int32),
        total_train_examples=np.array([total_train_examples], dtype=np.int32),
        official_test_examples=np.array([official_test_examples], dtype=np.int32),
        train_ratio=np.array([split.variant.train_ratio], dtype=np.float32),
        dev_ratio=np.array([split.variant.dev_ratio], dtype=np.float32),
        trigger_eval_ratio=np.array([split.variant.trigger_eval_ratio], dtype=np.float32),
        train_base_indices=split.train_base_indices,
        dev_indices=split.dev_indices,
        trigger_eval_indices=split.trigger_eval_indices,
        train_fractions=np.asarray(train_fractions, dtype=np.float32),
    )


def _format_percent(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return text.replace(".", "p")
