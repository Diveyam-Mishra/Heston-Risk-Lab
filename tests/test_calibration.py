from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from python.calibration import CalibrationConfig, calibrate_heston_to_market


@dataclass
class _Option:
    spot: float = 100.0
    strike: float = 100.0
    maturity: float = 0.5
    is_call: bool = True


@dataclass
class _Model:
    kappa: float = 2.0
    theta: float = 0.04
    sigma: float = 0.5
    rho: float = -0.7
    v0: float = 0.04
    rate: float = 0.02


@dataclass
class _SimCfg:
    num_paths: int = 1000
    num_steps: int = 32
    num_batches: int = 4
    seed: int = 1
    use_antithetic: bool = True


@dataclass
class _PriceResult:
    price: float
    std_error: float = 0.01


class _StubHestonModule:
    OptionParams = _Option
    HestonParams = _Model
    SimulationConfig = _SimCfg

    @staticmethod
    def price_option_cos(option: _Option, model: _Model, _num_terms: int) -> float:
        intrinsic = max(option.spot - option.strike, 0.0)
        return float(max(0.0, intrinsic + model.theta * option.maturity * 10.0))

    @staticmethod
    def price_option_qmc(option: _Option, model: _Model, cfg: _SimCfg) -> _PriceResult:
        _ = cfg
        value = _StubHestonModule.price_option_cos(option, model, 160)
        return _PriceResult(price=float(value), std_error=0.02)


def test_calibration_returns_expected_outputs(monkeypatch) -> None:
    market_df = pd.DataFrame(
        {
            "expiry": ["2026-06-01", "2026-06-01", "2026-09-01"],
            "maturity": [0.25, 0.25, 0.5],
            "strike": [95.0, 100.0, 105.0],
            "mid": [7.0, 4.2, 3.6],
            "open_interest": [100, 120, 130],
            "implied_vol": [0.2, 0.2, 0.2],
        }
    )

    monkeypatch.setattr("python.calibration._load_heston_module", lambda: _StubHestonModule())
    monkeypatch.setattr("python.calibration._option_chain_frame", lambda _cfg: (market_df.copy(), 100.0))

    cfg = CalibrationConfig(
        ticker="SPY",
        initial_samples=10,
        refine_steps=1,
        progress_every=100,
        max_runtime_seconds=0,
    )

    params, fitted, spot = calibrate_heston_to_market(cfg)

    assert spot == 100.0
    assert np.isfinite(params["objective"])
    assert {"model_price", "model_price_mc", "abs_error"}.issubset(fitted.columns)
    assert len(fitted) == len(market_df)
