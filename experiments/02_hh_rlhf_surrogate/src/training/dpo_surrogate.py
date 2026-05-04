"""
experiments/02_hh_rlhf_surrogate/src/training/dpo_surrogate.py

Fits the lightweight DPO surrogate model used by the HH-RLHF surrogate experiment.

"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DPOSurrogateFit:
    theta: np.ndarray
    final_loss: float
    gradient_norm: float


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def dpo_loss_gradient(
    theta: np.ndarray,
    deltas: np.ndarray,
    beta: float,
    reg_strength: float,
) -> np.ndarray:
    logits = beta * (deltas @ theta)
    weights = -beta * _sigmoid(-logits)
    return (deltas * weights[:, None]).mean(axis=0) + reg_strength * theta


def dpo_loss_hessian(
    theta: np.ndarray,
    deltas: np.ndarray,
    beta: float,
    reg_strength: float,
) -> np.ndarray:
    logits = beta * (deltas @ theta)
    weights = beta**2 * _sigmoid(logits) * _sigmoid(-logits)
    weighted_deltas = deltas * weights[:, None]
    feature_dim = deltas.shape[1]
    return (weighted_deltas.T @ deltas) / deltas.shape[0] + reg_strength * np.eye(feature_dim)


def fit_dpo_surrogate(
    deltas: np.ndarray,
    *,
    beta: float = 1.0,
    reg_strength: float = 0.05,
    max_iter: int = 100,
    tolerance: float = 1e-9,
) -> DPOSurrogateFit:
    if deltas.ndim != 2:
        raise ValueError("deltas must be a rank-2 array.")

    features = torch.tensor(deltas, dtype=torch.float32)
    theta = torch.nn.Parameter(torch.zeros(features.shape[1], dtype=torch.float32))
    optimizer = torch.optim.LBFGS(
        [theta],
        lr=1.0,
        max_iter=max_iter,
        tolerance_grad=tolerance,
        tolerance_change=tolerance,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        logits = beta * (features @ theta)
        loss = F.softplus(-logits).mean() + 0.5 * reg_strength * theta.pow(2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    final_loss = closure()
    gradient_norm = float(theta.grad.detach().norm().cpu())

    return DPOSurrogateFit(
        theta=theta.detach().cpu().numpy().astype(np.float64),
        final_loss=float(final_loss.detach().cpu()),
        gradient_norm=gradient_norm,
    )
