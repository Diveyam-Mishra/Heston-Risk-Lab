from __future__ import annotations

import importlib
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

try:
    from bs_utils import implied_volatility
except ModuleNotFoundError:  # pragma: no cover - import path depends on invocation style
    from python.bs_utils import implied_volatility


@dataclass
class CalibrationConfig:
    ticker: str = "SPY"
    risk_free_rate: float = 0.02
    max_expiries: int = 3
    max_strikes_per_expiry: int = 8
    min_days: int = 7
    max_days: int = 180
    min_open_interest: int = 50
    num_paths: int = 15000
    num_steps: int = 64
    num_batches: int = 6
    seed: int = 42
    initial_samples: int = 120
    refine_steps: int = 80
    max_runtime_seconds: int = 0
    progress_every: int = 10


def _load_heston_module():
    """Import the compiled heston_qmc module, probing common build folders if needed."""
    try:
        return importlib.import_module("heston_qmc")
    except ModuleNotFoundError:
        import sys

        root = Path(__file__).resolve().parents[1]
        for candidate in [root / "build" / "Release", root / "build" / "Debug", root / "build"]:
            if candidate.exists():
                sys.path.insert(0, str(candidate))
        return importlib.import_module("heston_qmc")


def _maturity_in_years(expiry: str) -> float:
    exp_dt = datetime.strptime(expiry, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    days = max(1.0, (exp_dt - now).total_seconds() / 86400.0)
    return days / 365.25


def _option_chain_frame(config: CalibrationConfig) -> tuple[pd.DataFrame, float]:
    """Fetch and filter option-chain points used in calibration objective evaluation."""
    yf = importlib.import_module("yfinance")
    tkr = yf.Ticker(config.ticker)

    hist = tkr.history(period="5d", auto_adjust=False)
    if hist.empty:
        raise ValueError(f"No price history for ticker {config.ticker}")
    spot = float(hist["Close"].dropna().iloc[-1])

    expiries = list(tkr.options)
    if not expiries:
        raise ValueError(f"No listed options found for ticker {config.ticker}")

    rows: list[dict] = []
    used_expiries = 0
    for expiry in expiries:
        maturity = _maturity_in_years(expiry)
        days = maturity * 365.25
        if days < config.min_days or days > config.max_days:
            continue

        chain = tkr.option_chain(expiry)
        calls = chain.calls.copy()
        if calls.empty:
            continue

        calls["maturity"] = maturity
        calls["expiry"] = expiry
        calls["mid"] = 0.5 * (calls["bid"].fillna(0.0) + calls["ask"].fillna(0.0))
        calls = calls[(calls["mid"] > 0.01) & (calls["openInterest"].fillna(0) >= config.min_open_interest)]

        moneyness = calls["strike"] / max(1e-8, spot)
        calls = calls[(moneyness >= 0.8) & (moneyness <= 1.2)].copy()
        if calls.empty:
            continue

        calls["moneyness_dist"] = (calls["strike"] / spot - 1.0).abs()
        calls = calls.sort_values("moneyness_dist").head(config.max_strikes_per_expiry)

        for _, row in calls.iterrows():
            rows.append(
                {
                    "expiry": row["expiry"],
                    "maturity": float(row["maturity"]),
                    "strike": float(row["strike"]),
                    "mid": float(row["mid"]),
                    "open_interest": float(row["openInterest"]),
                }
            )

        used_expiries += 1
        if used_expiries >= config.max_expiries:
            break

    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError("No eligible option rows after filters")

    out["implied_vol"] = out.apply(
        lambda r: implied_volatility(
            market_price=float(r["mid"]),
            spot=spot,
            strike=float(r["strike"]),
            maturity=float(r["maturity"]),
            rate=config.risk_free_rate,
            option_type="call",
        ),
        axis=1,
    )
    out = out[np.isfinite(out["implied_vol"])].copy()
    if out.empty:
        raise ValueError("No valid implied vol points after inversion")

    return out.reset_index(drop=True), spot


def calibrate_heston_to_market(config: CalibrationConfig) -> tuple[dict[str, float], pd.DataFrame, float]:
    """Calibrate Heston parameters using deterministic COS pricing and differential evolution."""
    heston_qmc = _load_heston_module()
    market_df, spot = _option_chain_frame(config)

    option = heston_qmc.OptionParams()
    option.spot = spot
    option.is_call = True

    sim_cfg = heston_qmc.SimulationConfig()
    sim_cfg.num_paths = config.num_paths
    sim_cfg.num_steps = config.num_steps
    sim_cfg.num_batches = config.num_batches
    sim_cfg.seed = config.seed
    sim_cfg.use_antithetic = True

    bounds = [
        (0.2, 8.0),
        (0.005, 0.2),
        (0.1, 2.0),
        (-0.95, -0.05),
        (0.005, 0.25),
    ]

    points = market_df[["strike", "maturity", "mid"]].to_numpy(dtype=float)
    weights = 1.0 / np.maximum(0.05, market_df["mid"].to_numpy(dtype=float))

    def objective(x: np.ndarray) -> float:
        kappa, theta, sigma, rho, v0 = [float(v) for v in x]

        model = heston_qmc.HestonParams()
        model.kappa = kappa
        model.theta = theta
        model.sigma = sigma
        model.rho = rho
        model.v0 = v0
        model.rate = config.risk_free_rate

        sq_err = 0.0
        weight_sum = 0.0
        for idx, (strike, maturity, market_mid) in enumerate(points):
            option.strike = float(strike)
            option.maturity = float(maturity)
            model_price = float(heston_qmc.price_option_cos(option, model, 160))
            w = float(weights[idx])
            sq_err += w * (model_price - float(market_mid)) ** 2
            weight_sum += w

        penalty = 0.0
        if sigma * sigma > 2.0 * kappa * theta:
            penalty += 10.0 * (sigma * sigma - 2.0 * kappa * theta)

        return sq_err / max(1e-8, weight_sum) + penalty

    start_time = time.perf_counter()

    def should_stop() -> bool:
        if config.max_runtime_seconds <= 0:
            return False
        return (time.perf_counter() - start_time) >= config.max_runtime_seconds

    iteration = {"count": 0}

    def progress_callback(xk: np.ndarray, convergence: float) -> bool:
        iteration["count"] += 1
        if iteration["count"] % max(1, int(config.progress_every)) == 0:
            elapsed = time.perf_counter() - start_time
            value = float(objective(np.asarray(xk, dtype=float)))
            print(
                f"[Calibration] de_iter={iteration['count']} objective={value:.6f} "
                f"convergence={float(convergence):.3e} elapsed={elapsed:.1f}s"
            )
        if should_stop():
            print("[Calibration] time cap reached during differential evolution")
            return True
        return False

    maxiter = max(1, int(config.refine_steps))
    popsize = max(5, int(np.ceil(max(1, int(config.initial_samples)) / len(bounds))))
    result = differential_evolution(  # type: ignore[call-arg]
        objective,
        bounds=bounds,
        rng=np.random.default_rng(int(config.seed)),
        maxiter=maxiter,
        popsize=popsize,
        tol=1e-8,
        workers=1,
        updating="deferred",
        polish=True,
        callback=progress_callback,
    )

    if not result.success and not should_stop():
        message = str(result.message)
        if "maximum number of iterations" not in message.lower():
            raise RuntimeError(f"Calibration optimization failed: {result.message}")

    best = [float(v) for v in np.asarray(result.x, dtype=float)]
    best_fun = float(result.fun)
    calibrated = {
        "kappa": best[0],
        "theta": best[1],
        "sigma": best[2],
        "rho": best[3],
        "v0": best[4],
        "rate": config.risk_free_rate,
        "objective": float(best_fun),
        "spot": float(spot),
    }

    model = heston_qmc.HestonParams()
    model.kappa = calibrated["kappa"]
    model.theta = calibrated["theta"]
    model.sigma = calibrated["sigma"]
    model.rho = calibrated["rho"]
    model.v0 = calibrated["v0"]
    model.rate = calibrated["rate"]

    model_prices: list[float] = []
    model_prices_mc: list[float] = []
    option.strike = 100.0
    option.maturity = 0.25
    for _, row in market_df.iterrows():
        option.strike = float(row["strike"])
        option.maturity = float(row["maturity"])
        model_prices.append(float(heston_qmc.price_option_cos(option, model, 200)))
        model_prices_mc.append(float(heston_qmc.price_option_qmc(option, model, sim_cfg).price))

    calibrated_df = market_df.copy()
    calibrated_df["model_price"] = np.array(model_prices, dtype=float)
    calibrated_df["model_price_mc"] = np.array(model_prices_mc, dtype=float)
    calibrated_df["abs_error"] = (calibrated_df["model_price"] - calibrated_df["mid"]).abs()

    return calibrated, calibrated_df, float(spot)
