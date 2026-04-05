from __future__ import annotations

import sys
import math
from pathlib import Path

import pytest


def _import_heston_qmc():
    root = Path(__file__).resolve().parents[1]
    candidates = [
        root / "build" / "Release",
        root / "build" / "Debug",
        root / "build",
    ]

    for path in candidates:
        if path.exists():
            sys.path.insert(0, str(path))

    try:
        import heston_qmc  # type: ignore

        return heston_qmc
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"heston_qmc module is not available: {exc}")


@pytest.fixture(scope="module")
def heston_qmc_module():
    return _import_heston_qmc()


@pytest.fixture(scope="module")
def default_model(heston_qmc_module):
    model = heston_qmc_module.HestonParams()
    model.kappa = 2.0
    model.theta = 0.04
    model.sigma = 0.5
    model.rho = -0.7
    model.v0 = 0.04
    model.rate = 0.02
    return model


@pytest.fixture(scope="module")
def default_simulation(heston_qmc_module):
    cfg = heston_qmc_module.SimulationConfig()
    cfg.num_paths = 12000
    cfg.num_steps = 48
    cfg.num_batches = 6
    cfg.seed = 42
    cfg.use_antithetic = True
    return cfg


def _make_option(heston_qmc_module, *, spot: float, strike: float = 100.0, maturity: float = 0.5, is_call: bool = True):
    option = heston_qmc_module.OptionParams()
    option.spot = spot
    option.strike = strike
    option.maturity = maturity
    option.is_call = is_call
    return option


def test_call_price_respects_basic_bounds(heston_qmc_module, default_model, default_simulation) -> None:
    option = _make_option(heston_qmc_module, spot=100.0, strike=100.0, maturity=0.5, is_call=True)
    result = heston_qmc_module.price_option_qmc(option, default_model, default_simulation)

    lower_bound = max(0.0, option.spot - option.strike * math.exp(-default_model.rate * option.maturity))

    assert result.price >= lower_bound - 0.5
    assert result.price <= option.spot + 1e-9
    assert result.std_error > 0.0


def test_call_price_increases_with_spot(heston_qmc_module, default_model, default_simulation) -> None:
    low_spot_option = _make_option(heston_qmc_module, spot=90.0)
    high_spot_option = _make_option(heston_qmc_module, spot=110.0)

    low_price = heston_qmc_module.price_option_qmc(low_spot_option, default_model, default_simulation).price
    high_price = heston_qmc_module.price_option_qmc(high_spot_option, default_model, default_simulation).price

    assert high_price > low_price


def test_finite_difference_greeks_have_expected_signs(heston_qmc_module, default_model, default_simulation) -> None:
    option = _make_option(heston_qmc_module, spot=100.0, strike=100.0, maturity=0.5, is_call=True)
    greeks = heston_qmc_module.finite_difference_greeks(option, default_model, default_simulation, 0.01, 0.01)

    assert 0.0 < greeks.delta < 1.0
    assert greeks.gamma > 0.0
    assert greeks.vega > 0.0


def test_bootstrap_cumulative_shocks_output(heston_qmc_module) -> None:
    returns = [-0.03, 0.01, 0.015, -0.02, 0.005, 0.02]
    shocks = heston_qmc_module.bootstrap_cumulative_shocks(returns, 5, 10, 123)

    assert len(shocks) == 10
    assert all(value > 0.0 for value in shocks)


def test_sobol_pricing_mode_runs_and_is_stable(heston_qmc_module, default_model) -> None:
    option = _make_option(heston_qmc_module, spot=100.0, strike=100.0, maturity=0.5, is_call=True)

    halton_cfg = heston_qmc_module.SimulationConfig()
    halton_cfg.num_paths = 12000
    halton_cfg.num_steps = 48
    halton_cfg.num_batches = 8
    halton_cfg.seed = 7
    halton_cfg.use_antithetic = True
    halton_cfg.use_sobol = False

    sobol_cfg = heston_qmc_module.SimulationConfig()
    sobol_cfg.num_paths = halton_cfg.num_paths
    sobol_cfg.num_steps = halton_cfg.num_steps
    sobol_cfg.num_batches = halton_cfg.num_batches
    sobol_cfg.seed = halton_cfg.seed
    sobol_cfg.use_antithetic = True
    sobol_cfg.use_sobol = True

    halton_px = heston_qmc_module.price_option_qmc(option, default_model, halton_cfg)
    sobol_px = heston_qmc_module.price_option_qmc(option, default_model, sobol_cfg)

    assert sobol_px.price > 0.0
    assert sobol_px.std_error > 0.0
    assert math.isfinite(sobol_px.price)
    assert sobol_px.std_error <= 2.5 * halton_px.std_error
