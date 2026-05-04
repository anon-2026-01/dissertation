"""
experiments/02_hh_rlhf_surrogate/src/utils/poison_sweep_utils.py

Shared functions for poison-rate parsing, bootstrap intervals, and poison-reference construction.

"""

from __future__ import annotations

import numpy as np

from src.poisoning.apply_poisoning import apply_trigger_poisoning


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
