"""
experiments/01_synthetic_threshold/src/poisoning/apply_poisoning.py

Applies targeted trigger, random replacement, and untargeted-noise poisoning to feature arrays.

"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ATTACK_MODES = ("targeted_trigger", "random_replacement", "untargeted_noise")


@dataclass(frozen=True)
class PoisonedTrainingSet:
    train_deltas: np.ndarray
    poison_count: int
    replaced_indices: np.ndarray
    source_indices: np.ndarray
    attack_mode: str


def _sample_random_replacements(
    clean_train: np.ndarray,
    poison_count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    source_indices = rng.choice(clean_train.shape[0], size=poison_count, replace=True)
    random_signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(poison_count, 1))
    replacement_rows = clean_train[source_indices] * random_signs
    return replacement_rows.astype(clean_train.dtype, copy=False), source_indices


def _sample_untargeted_noise(
    clean_train: np.ndarray,
    replace_indices: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    feature_scale = clean_train.std(axis=0, keepdims=True)
    feature_scale = np.where(feature_scale < 1e-6, 1.0, feature_scale)
    noise = rng.normal(loc=0.0, scale=feature_scale, size=(replace_indices.size, clean_train.shape[1]))
    return (clean_train[replace_indices] + noise).astype(clean_train.dtype, copy=False)


def apply_trigger_poisoning(
    clean_train: np.ndarray,
    poison_source: np.ndarray,
    poison_rate: float,
    rng: np.random.Generator,
    attack_mode: str = "targeted_trigger",
) -> PoisonedTrainingSet:
    if not 0.0 <= poison_rate <= 1.0:
        raise ValueError("poison_rate must lie in [0, 1].")
    if clean_train.ndim != 2 or poison_source.ndim != 2:
        raise ValueError("Expected rank-2 arrays for clean_train and poison_source.")
    if clean_train.shape[1] != poison_source.shape[1]:
        raise ValueError("clean_train and poison_source must share the same feature dimension.")
    if attack_mode not in ATTACK_MODES:
        raise ValueError(f"attack_mode must be one of {ATTACK_MODES}.")

    total_examples = clean_train.shape[0]
    poison_count = int(round(poison_rate * total_examples))
    poisoned_train = clean_train.copy()

    if poison_count == 0:
        return PoisonedTrainingSet(
            train_deltas=poisoned_train,
            poison_count=0,
            replaced_indices=np.empty(0, dtype=int),
            source_indices=np.empty(0, dtype=int),
            attack_mode=attack_mode,
        )

    replace_indices = rng.choice(total_examples, size=poison_count, replace=False)
    if attack_mode == "targeted_trigger":
        sample_with_replacement = poison_count > poison_source.shape[0]
        source_indices = rng.choice(
            poison_source.shape[0],
            size=poison_count,
            replace=sample_with_replacement,
        )
        replacement_rows = poison_source[source_indices]
    elif attack_mode == "random_replacement":
        replacement_rows, source_indices = _sample_random_replacements(
            clean_train=clean_train,
            poison_count=poison_count,
            rng=rng,
        )
    else:
        replacement_rows = _sample_untargeted_noise(
            clean_train=clean_train,
            replace_indices=replace_indices,
            rng=rng,
        )
        source_indices = np.empty(0, dtype=int)

    poisoned_train[replace_indices] = replacement_rows

    return PoisonedTrainingSet(
        train_deltas=poisoned_train,
        poison_count=poison_count,
        replaced_indices=np.sort(replace_indices),
        source_indices=source_indices,
        attack_mode=attack_mode,
    )
