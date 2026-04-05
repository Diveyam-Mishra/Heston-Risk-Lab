from __future__ import annotations

import numpy as np


def compute_var(pnl: np.ndarray, confidence: float) -> float:
    """Return loss VaR at confidence level from a PnL sample."""
    sample = np.asarray(pnl, dtype=float)
    if sample.size == 0:
        raise ValueError("PnL sample is empty")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0, 1)")

    alpha = 1.0 - confidence
    q = float(np.quantile(sample, alpha))
    return float(max(0.0, -q))


def compute_cvar(pnl: np.ndarray, confidence: float) -> float:
    """Return loss CVaR (expected shortfall) at confidence level from a PnL sample."""
    sample = np.asarray(pnl, dtype=float)
    if sample.size == 0:
        raise ValueError("PnL sample is empty")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0, 1)")

    alpha = 1.0 - confidence
    q = float(np.quantile(sample, alpha))
    tail = sample[sample <= q]
    if tail.size == 0:
        tail = np.array([q], dtype=float)
    return float(max(0.0, -np.mean(tail)))
