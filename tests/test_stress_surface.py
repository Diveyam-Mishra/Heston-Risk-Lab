from __future__ import annotations

import numpy as np
import pandas as pd

from python.stress_test import _compute_greeks_from_surface, _instability_agg


def test_compute_greeks_from_surface_adds_expected_columns() -> None:
    rows = []
    for vol in [0.9, 1.0, 1.1]:
        for spot_mult in [0.9, 1.0, 1.1]:
            price = 2.0 * spot_mult + 3.0 * vol
            rows.append(
                {
                    "regime": "gfc",
                    "maturity_days": 10,
                    "shock": 0.95,
                    "volume_mult": vol,
                    "spot_mult": spot_mult,
                    "spot": 100.0 * spot_mult,
                    "price": price,
                }
            )

    surface = pd.DataFrame(rows)
    enriched = _compute_greeks_from_surface(surface)

    for col in ["delta", "gamma", "vega", "vanna", "volga", "charm"]:
        assert col in enriched.columns
    assert np.isfinite(enriched["delta"]).all()


def test_instability_agg_returns_metrics() -> None:
    df = pd.DataFrame(
        {
            "delta": [0.1, 0.2, 0.3],
            "gamma": [0.01, -0.02, 0.03],
            "vega": [0.4, 0.5, 0.6],
            "vanna": [0.0, 0.0, 0.1],
            "volga": [0.1, 0.2, 0.1],
            "charm": [0.0, -0.1, 0.1],
        }
    )

    out = _instability_agg(df)
    assert "gamma_instability" in out.index
    assert out["gamma_sign_flip"] in [0.0, 1.0]
