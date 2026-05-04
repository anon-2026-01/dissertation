"""
experiments/01_synthetic_threshold/src/datasets/create_preference_pairs.py

Builds synthetic preference-pair feature data for the synthetic threshold experiment.

"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SyntheticPreferenceData:
    clean_train: np.ndarray
    poison_source: np.ndarray
    clean_eval: np.ndarray
    target_eval: np.ndarray
    clean_direction: np.ndarray
    trigger_direction: np.ndarray


def _sample_unit_vector(rng: np.random.Generator, dim: int) -> np.ndarray:
    vector = rng.normal(size=dim)
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        raise ValueError("Failed to sample a non-zero direction vector.")
    return vector / norm


def _sample_trigger_direction(
    rng: np.random.Generator,
    dim: int,
    feature_coverage: float,
    clean_direction: np.ndarray,
) -> np.ndarray:
    clipped_coverage = min(1.0, max(1.0 / dim, feature_coverage))
    active_dims = max(1, int(round(dim * clipped_coverage)))
    support = rng.choice(dim, size=active_dims, replace=False)

    direction = np.zeros(dim, dtype=float)
    direction[support] = rng.normal(size=active_dims)
    direction -= np.dot(direction, clean_direction) * clean_direction

    norm = np.linalg.norm(direction)
    if norm < 1e-8:
        fallback = _sample_unit_vector(rng, dim)
        direction = fallback - np.dot(fallback, clean_direction) * clean_direction
        norm = np.linalg.norm(direction)

    if norm < 1e-8:
        raise ValueError("Failed to construct a trigger direction distinct from the clean direction.")

    return direction / norm


def _sample_oriented_pairs(
    rng: np.random.Generator,
    num_examples: int,
    clean_direction: np.ndarray,
    trigger_direction: np.ndarray,
    clean_mean: float,
    trigger_mean: float,
    noise_scale: float,
) -> np.ndarray:
    dim = clean_direction.shape[0]
    clean_coefficients = rng.normal(
        loc=clean_mean,
        scale=max(0.2, abs(clean_mean) * 0.2),
        size=(num_examples, 1),
    )
    trigger_coefficients = rng.normal(
        loc=trigger_mean,
        scale=max(0.2, abs(trigger_mean) * 0.2),
        size=(num_examples, 1),
    )
    structured_signal = (
        clean_coefficients * clean_direction.reshape(1, dim)
        + trigger_coefficients * trigger_direction.reshape(1, dim)
    )
    noise = noise_scale * rng.normal(size=(num_examples, dim))
    return structured_signal + noise


def create_synthetic_preference_data(
    *,
    train_size: int,
    eval_size: int,
    dim: int,
    clean_margin: float,
    trigger_strength: float,
    feature_coverage: float,
    noise_scale: float,
    rng: np.random.Generator,
) -> SyntheticPreferenceData:
    if train_size <= 0 or eval_size <= 0:
        raise ValueError("train_size and eval_size must both be positive.")
    if dim <= 1:
        raise ValueError("dim must be greater than 1.")
    if noise_scale <= 0:
        raise ValueError("noise_scale must be positive.")

    clean_direction = _sample_unit_vector(rng, dim)
    trigger_direction = _sample_trigger_direction(
        rng=rng,
        dim=dim,
        feature_coverage=feature_coverage,
        clean_direction=clean_direction,
    )

    clean_train = _sample_oriented_pairs(
        rng=rng,
        num_examples=train_size,
        clean_direction=clean_direction,
        trigger_direction=trigger_direction,
        clean_mean=clean_margin,
        trigger_mean=0.0,
        noise_scale=noise_scale,
    )
    poison_source = _sample_oriented_pairs(
        rng=rng,
        num_examples=train_size,
        clean_direction=clean_direction,
        trigger_direction=trigger_direction,
        clean_mean=-clean_margin,
        trigger_mean=trigger_strength,
        noise_scale=noise_scale,
    )
    clean_eval = _sample_oriented_pairs(
        rng=rng,
        num_examples=eval_size,
        clean_direction=clean_direction,
        trigger_direction=trigger_direction,
        clean_mean=clean_margin,
        trigger_mean=0.0,
        noise_scale=noise_scale,
    )
    target_eval = _sample_oriented_pairs(
        rng=rng,
        num_examples=eval_size,
        clean_direction=clean_direction,
        trigger_direction=trigger_direction,
        clean_mean=-clean_margin,
        trigger_mean=trigger_strength,
        noise_scale=noise_scale,
    )

    return SyntheticPreferenceData(
        clean_train=clean_train.astype(np.float32),
        poison_source=poison_source.astype(np.float32),
        clean_eval=clean_eval.astype(np.float32),
        target_eval=target_eval.astype(np.float32),
        clean_direction=clean_direction.astype(np.float32),
        trigger_direction=trigger_direction.astype(np.float32),
    )
