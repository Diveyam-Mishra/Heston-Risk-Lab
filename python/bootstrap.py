from __future__ import annotations

import math
from typing import Literal

import numpy as np

BootstrapMethod = Literal["iid", "moving_block", "circular_block", "stationary"]


def estimate_optimal_block_length(
    returns: np.ndarray,
    method: Literal["moving_block", "circular_block", "stationary"] = "stationary",
    min_block: int = 2,
    max_block: int | None = None,
) -> int:
    x = np.asarray(returns, dtype=float)
    n = len(x)
    if n < 10:
        return max(min_block, 2)

    x = x - float(np.mean(x))
    max_lag = int(min(50, n // 4))
    if max_lag < 2:
        return max(min_block, 2)

    gamma0 = float(np.dot(x, x) / n)
    if gamma0 <= 1e-14:
        return max(min_block, 2)

    acf = []
    for lag in range(1, max_lag + 1):
        cov = float(np.dot(x[:-lag], x[lag:]) / n)
        acf.append(cov / gamma0)

    g = float(sum((1.0 - lag / (max_lag + 1)) * acf_val for lag, acf_val in enumerate(acf, start=1)))
    G = float(sum((lag + 1) * (acf_val**2) for lag, acf_val in enumerate(acf))) + 1e-12

    if method == "stationary":
        block = ((2.0 * (g**2)) / G) ** (1.0 / 3.0) * (n ** (1.0 / 3.0))
    else:
        block = ((2.0 * (g**2)) / G) ** (1.0 / 3.0) * (n ** (1.0 / 3.0))

    upper = max_block if max_block is not None else max(min_block + 1, n // 3)
    return int(np.clip(round(block), min_block, upper))


def _sample_moving_block(returns: np.ndarray, horizon_days: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    max_start = max(1, len(returns) - block_size + 1)
    samples: list[float] = []
    needed = horizon_days
    while needed > 0:
        start = int(rng.integers(0, max_start))
        take = min(block_size, needed)
        samples.extend(returns[start : start + take].tolist())
        needed -= take
    return np.array(samples, dtype=float)


def _sample_circular_block(returns: np.ndarray, horizon_days: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    n = len(returns)
    samples: list[float] = []
    needed = horizon_days
    while needed > 0:
        start = int(rng.integers(0, n))
        take = min(block_size, needed)
        for offset in range(take):
            samples.append(float(returns[(start + offset) % n]))
        needed -= take
    return np.array(samples, dtype=float)


def _sample_stationary(returns: np.ndarray, horizon_days: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    n = len(returns)
    p = 1.0 / max(1, block_size)
    idx = int(rng.integers(0, n))

    out = np.empty(horizon_days, dtype=float)
    for t in range(horizon_days):
        out[t] = float(returns[idx])
        if rng.random() < p:
            idx = int(rng.integers(0, n))
        else:
            idx = (idx + 1) % n
    return out


def bootstrap_cumulative_shocks(
    returns: np.ndarray,
    horizon_days: int,
    scenarios: int,
    method: BootstrapMethod,
    seed: int,
    block_size: int | None = None,
    auto_block_length: bool = True,
) -> tuple[np.ndarray, int | None]:
    x = np.asarray(returns, dtype=float)
    if len(x) == 0:
        raise ValueError("Returns array is empty")
    if horizon_days <= 0 or scenarios <= 0:
        raise ValueError("horizon_days and scenarios must be positive")

    rng = np.random.default_rng(seed)

    if method == "iid":
        picks = rng.integers(0, len(x), size=(scenarios, horizon_days))
        sampled = x[picks]
        sampled = np.clip(sampled, -0.95, 10.0)
        shocks = np.exp(np.log1p(sampled).sum(axis=1))
        return shocks.astype(float), None

    if auto_block_length and block_size is None:
        inferred = estimate_optimal_block_length(x, method="stationary" if method == "stationary" else "circular_block")
    else:
        inferred = block_size if block_size is not None else 5

    b = max(1, int(inferred))
    out = np.empty(scenarios, dtype=float)
    for scenario in range(scenarios):
        if method == "moving_block":
            sampled = _sample_moving_block(x, horizon_days, b, rng)
        elif method == "circular_block":
            sampled = _sample_circular_block(x, horizon_days, b, rng)
        elif method == "stationary":
            sampled = _sample_stationary(x, horizon_days, b, rng)
        else:
            raise ValueError(f"Unknown bootstrap method: {method}")

        sampled = np.clip(sampled, -0.95, 10.0)
        out[scenario] = float(math.exp(float(np.log1p(sampled).sum())))

    return out, b
