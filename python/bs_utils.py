from __future__ import annotations

import math
from typing import Literal

from scipy.optimize import brentq


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: float,
    option_type: Literal["call", "put"] = "call",
) -> float:
    if maturity <= 0.0:
        intrinsic = max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)
        return float(intrinsic)

    sigma = max(1e-8, sigma)
    sqrt_t = math.sqrt(maturity)
    d1 = (math.log(max(1e-12, spot / strike)) + (rate + 0.5 * sigma * sigma) * maturity) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t

    if option_type == "call":
        return float(spot * _norm_cdf(d1) - strike * math.exp(-rate * maturity) * _norm_cdf(d2))
    return float(strike * math.exp(-rate * maturity) * _norm_cdf(-d2) - spot * _norm_cdf(-d1))


def implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: Literal["call", "put"] = "call",
    low: float = 1e-4,
    high: float = 5.0,
) -> float:
    if market_price <= 0.0 or maturity <= 0.0:
        return float("nan")

    def objective(sig: float) -> float:
        return black_scholes_price(spot, strike, maturity, rate, sig, option_type=option_type) - market_price

    try:
        root = brentq(objective, low, high, maxiter=200)
        if isinstance(root, tuple):
            return float(root[0])
        return float(root)
    except ValueError:
        return float("nan")
