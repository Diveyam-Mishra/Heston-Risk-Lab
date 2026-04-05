from __future__ import annotations

import numpy as np
import pandas as pd

from python.portfolio_risk import PortfolioRiskConfig, aggregate_portfolio_risk
from python.var_cvar import compute_cvar, compute_var


def test_var_cvar_are_non_negative_losses() -> None:
    pnl = np.array([-4.0, -1.0, 0.0, 1.5, 2.0], dtype=float)
    var95 = compute_var(pnl, 0.95)
    cvar95 = compute_cvar(pnl, 0.95)

    assert var95 >= 0.0
    assert cvar95 >= var95


def test_aggregate_portfolio_risk_outputs_expected_columns() -> None:
    surface = pd.DataFrame(
        {
            "regime": ["gfc"] * 4,
            "shock": [0.9, 1.0, 1.1, 1.2],
            "maturity_days": [10, 10, 10, 10],
            "spot_mult": [1.0, 1.0, 1.0, 1.0],
            "volume_mult": [1.0, 1.0, 1.0, 1.0],
            "spot": [90.0, 100.0, 110.0, 120.0],
            "delta": [0.4, 0.45, 0.5, 0.55],
            "gamma": [0.01, 0.01, 0.01, 0.01],
            "vega": [0.2, 0.2, 0.2, 0.2],
            "vanna": [0.0, 0.0, 0.0, 0.0],
            "volga": [0.0, 0.0, 0.0, 0.0],
            "charm": [0.0, 0.0, 0.0, 0.0],
        }
    )
    positions = pd.DataFrame(
        [
            {"instrument": "book_a", "quantity": 2.0, "spot": 100.0},
            {"instrument": "book_b", "quantity": 1.0, "spot": 95.0},
        ]
    )

    scenarios, summary = aggregate_portfolio_risk(
        surface=surface,
        positions=positions,
        cfg=PortfolioRiskConfig(var_levels=(0.95, 0.99)),
    )

    assert not scenarios.empty
    assert not summary.empty
    assert {"pnl_total", "book_delta", "book_gamma", "book_vega"}.issubset(scenarios.columns)
    assert {"var_95", "cvar_95", "var_99", "cvar_99"}.issubset(summary.columns)
