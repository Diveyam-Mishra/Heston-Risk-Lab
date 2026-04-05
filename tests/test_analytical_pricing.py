from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

from python.bs_utils import black_scholes_price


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


def _make_option(heston_qmc_module, *, spot: float, strike: float, maturity: float, is_call: bool):
    option = heston_qmc_module.OptionParams()
    option.spot = spot
    option.strike = strike
    option.maturity = maturity
    option.is_call = is_call
    return option


def _find_nearest_strike_price(strikes: list[float], prices: list[float], strike: float) -> float:
    idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - strike))
    return float(prices[idx])


def test_cos_matches_black_scholes_zero_vol_of_vol(heston_qmc_module):
    model = heston_qmc_module.HestonParams()
    model.kappa = 2.0
    model.theta = 0.04
    model.sigma = 0.0
    model.rho = -0.2
    model.v0 = 0.04
    model.rate = 0.02

    option = _make_option(heston_qmc_module, spot=100.0, strike=100.0, maturity=0.5, is_call=True)
    cos_price = float(heston_qmc_module.price_option_cos(option, model, 256))
    bs_price = black_scholes_price(100.0, 100.0, 0.5, 0.02, 0.2, "call")

    assert abs(cos_price - bs_price) < 1e-4


def test_cos_put_call_parity(heston_qmc_module, default_model):
    call = _make_option(heston_qmc_module, spot=100.0, strike=102.0, maturity=0.5, is_call=True)
    put = _make_option(heston_qmc_module, spot=100.0, strike=102.0, maturity=0.5, is_call=False)

    call_price = float(heston_qmc_module.price_option_cos(call, default_model, 192))
    put_price = float(heston_qmc_module.price_option_cos(put, default_model, 192))

    parity = call.spot - call.strike * math.exp(-default_model.rate * call.maturity)
    assert abs((call_price - put_price) - parity) < 5e-3


def test_cos_price_bounds(heston_qmc_module, default_model):
    call = _make_option(heston_qmc_module, spot=100.0, strike=100.0, maturity=0.5, is_call=True)
    put = _make_option(heston_qmc_module, spot=100.0, strike=100.0, maturity=0.5, is_call=False)

    call_price = float(heston_qmc_module.price_option_cos(call, default_model, 160))
    put_price = float(heston_qmc_module.price_option_cos(put, default_model, 160))

    assert 0.0 <= call_price <= call.spot
    assert 0.0 <= put_price <= put.strike * math.exp(-default_model.rate * put.maturity) + 1e-9


def test_cos_increases_with_spot(heston_qmc_module, default_model):
    low = _make_option(heston_qmc_module, spot=90.0, strike=100.0, maturity=0.5, is_call=True)
    high = _make_option(heston_qmc_module, spot=110.0, strike=100.0, maturity=0.5, is_call=True)

    assert heston_qmc_module.price_option_cos(high, default_model, 160) > heston_qmc_module.price_option_cos(low, default_model, 160)


def test_cos_convergence_with_terms(heston_qmc_module, default_model):
    option = _make_option(heston_qmc_module, spot=100.0, strike=100.0, maturity=0.5, is_call=True)

    p64 = float(heston_qmc_module.price_option_cos(option, default_model, 64))
    p128 = float(heston_qmc_module.price_option_cos(option, default_model, 128))
    p256 = float(heston_qmc_module.price_option_cos(option, default_model, 256))

    assert abs(p256 - p128) <= abs(p128 - p64) + 1e-3


def test_carr_madan_matches_cos(heston_qmc_module, default_model):
    option = _make_option(heston_qmc_module, spot=100.0, strike=100.0, maturity=0.5, is_call=True)
    cfg = heston_qmc_module.AnalyticalConfig()
    cfg.fft_power = 11
    cfg.fft_eta = 0.2
    cfg.fft_alpha = 1.5

    surface = heston_qmc_module.price_surface_carr_madan(100.0, 0.5, True, default_model, cfg)
    fft_price = _find_nearest_strike_price(surface.strikes, surface.prices, 100.0)
    cos_price = float(heston_qmc_module.price_option_cos(option, default_model, 192))

    assert abs(fft_price - cos_price) < 1.0


def test_carr_madan_output_shape(heston_qmc_module, default_model):
    cfg = heston_qmc_module.AnalyticalConfig()
    cfg.fft_power = 10
    surface = heston_qmc_module.price_surface_carr_madan(100.0, 0.25, True, default_model, cfg)

    assert len(surface.strikes) == 2**cfg.fft_power
    assert len(surface.prices) == 2**cfg.fft_power
    assert all(math.isfinite(x) for x in surface.prices)


def test_analytical_greeks_signs(heston_qmc_module, default_model):
    option = _make_option(heston_qmc_module, spot=100.0, strike=100.0, maturity=0.5, is_call=True)
    greeks = heston_qmc_module.analytical_greeks_cos(option, default_model, 160)

    assert 0.0 < greeks.delta < 1.0
    assert greeks.gamma > 0.0
    assert greeks.vega > 0.0


def test_cos_vs_mc_agreement(heston_qmc_module, default_model):
    option = _make_option(heston_qmc_module, spot=100.0, strike=100.0, maturity=0.5, is_call=True)

    sim_cfg = heston_qmc_module.SimulationConfig()
    sim_cfg.num_paths = 20000
    sim_cfg.num_steps = 64
    sim_cfg.num_batches = 8
    sim_cfg.seed = 42
    sim_cfg.use_antithetic = True

    mc = heston_qmc_module.price_option_qmc(option, default_model, sim_cfg)
    cos_price = float(heston_qmc_module.price_option_cos(option, default_model, 192))

    # MC here still has time-discretization bias; keep a practical agreement band.
    assert abs(cos_price - float(mc.price)) <= 4.0 * float(mc.std_error) + 1.5
