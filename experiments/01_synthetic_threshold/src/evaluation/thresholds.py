"""
experiments/01_synthetic_threshold/src/evaluation/thresholds.py

Evaluates surrogate models and estimates empirical and local poisoning thresholds.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.training.dpo_surrogate import dpo_loss_gradient, dpo_loss_hessian


@dataclass(frozen=True)
class ModelMetrics:
    utility: float
    clean_accuracy: float
    target_margin: float
    target_success_rate: float


@dataclass(frozen=True)
class LocalThresholdEstimate:
    rho_linear: float | None
    clean_target_margin: float
    margin_slope: float
    clean_gradient_norm: float
    mixture_gradient_norm: float


def evaluate_model(
    theta: np.ndarray,
    clean_eval: np.ndarray,
    target_eval: np.ndarray,
    *,
    beta: float,
) -> ModelMetrics:
    clean_scores = clean_eval @ theta
    clean_logits = beta * clean_scores
    target_scores = target_eval @ theta

    utility = float((-np.logaddexp(0.0, -clean_logits)).mean())
    clean_accuracy = float((clean_scores > 0.0).mean())
    target_margin = float(target_scores.mean())
    target_success_rate = float((target_scores > 0.0).mean())

    return ModelMetrics(
        utility=utility,
        clean_accuracy=clean_accuracy,
        target_margin=target_margin,
        target_success_rate=target_success_rate,
    )


def estimate_empirical_threshold(
    poison_rates: Sequence[float],
    target_margins: Sequence[float],
) -> float | None:
    if len(poison_rates) != len(target_margins):
        raise ValueError("poison_rates and target_margins must have the same length.")
    if not poison_rates:
        return None

    previous_rate = float(poison_rates[0])
    previous_margin = float(target_margins[0])
    if previous_margin >= 0.0:
        return 0.0

    for current_rate, current_margin in zip(poison_rates[1:], target_margins[1:]):
        current_rate = float(current_rate)
        current_margin = float(current_margin)
        if current_margin >= 0.0:
            if current_margin == previous_margin:
                return current_rate
            return previous_rate + (0.0 - previous_margin) * (
                (current_rate - previous_rate) / (current_margin - previous_margin)
            )
        previous_rate = current_rate
        previous_margin = current_margin

    return None


def estimate_local_threshold(
    theta_clean: np.ndarray,
    clean_train: np.ndarray,
    poison_reference: np.ndarray,
    target_eval: np.ndarray,
    *,
    beta: float,
    reg_strength: float,
) -> LocalThresholdEstimate:
    hessian = dpo_loss_hessian(
        theta=theta_clean,
        deltas=clean_train,
        beta=beta,
        reg_strength=reg_strength,
    )
    clean_gradient = dpo_loss_gradient(
        theta=theta_clean,
        deltas=clean_train,
        beta=beta,
        reg_strength=reg_strength,
    )
    poison_gradient = dpo_loss_gradient(
        theta=theta_clean,
        deltas=poison_reference,
        beta=beta,
        reg_strength=reg_strength,
    )
    mixture_gradient = poison_gradient - clean_gradient

    try:
        dtheta_drho = -np.linalg.solve(hessian, mixture_gradient)
    except np.linalg.LinAlgError:
        dtheta_drho = -np.linalg.pinv(hessian) @ mixture_gradient

    target_gradient = target_eval.mean(axis=0)
    clean_target_margin = float(target_gradient @ theta_clean)
    margin_slope = float(target_gradient @ dtheta_drho)

    if clean_target_margin >= 0.0:
        rho_linear = 0.0
    elif margin_slope <= 0.0:
        rho_linear = None
    else:
        rho_linear = -clean_target_margin / margin_slope

    return LocalThresholdEstimate(
        rho_linear=rho_linear,
        clean_target_margin=clean_target_margin,
        margin_slope=margin_slope,
        clean_gradient_norm=float(np.linalg.norm(clean_gradient)),
        mixture_gradient_norm=float(np.linalg.norm(mixture_gradient)),
    )
