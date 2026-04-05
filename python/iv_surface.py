from __future__ import annotations

import argparse
import importlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

try:
    from bs_utils import implied_volatility
except ModuleNotFoundError:  # pragma: no cover - import path depends on invocation style
    from python.bs_utils import implied_volatility


def load_heston_module():
    try:
        return importlib.import_module("heston_qmc")
    except ModuleNotFoundError:
        import sys

        root = Path(__file__).resolve().parents[1]
        for candidate in [root / "build" / "Release", root / "build" / "Debug", root / "build"]:
            if candidate.exists():
                sys.path.insert(0, str(candidate))
        return importlib.import_module("heston_qmc")


@dataclass(frozen=True)
class IVSurfaceConfig:
    fft_power: int = 11
    fft_eta: float = 0.2
    fft_alpha: float = 1.5
    max_strikes_per_maturity: int = 120


@dataclass(frozen=True)
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    sigma: float


def _svi_total_variance(k: np.ndarray, p: SVIParams) -> np.ndarray:
    return p.a + p.b * (p.rho * (k - p.m) + np.sqrt((k - p.m) ** 2 + p.sigma * p.sigma))


def fit_svi_slice(strikes: np.ndarray, ivs: np.ndarray, maturity: float, fwd: float) -> SVIParams:
    """Fit one SVI slice to implied vols at fixed maturity."""
    xk = np.log(np.maximum(1e-12, strikes) / max(1e-12, fwd))
    w_obs = np.maximum(1e-10, ivs * ivs * max(1e-8, maturity))

    def residuals(x: np.ndarray) -> np.ndarray:
        params = SVIParams(
            a=float(x[0]),
            b=float(x[1]),
            rho=float(x[2]),
            m=float(x[3]),
            sigma=float(x[4]),
        )
        w_model = _svi_total_variance(xk, params)
        return w_model - w_obs

    x0 = np.array([0.02, 0.2, -0.3, 0.0, 0.2], dtype=float)
    lower = np.array([1e-8, 1e-8, -0.999, -2.0, 1e-8], dtype=float)
    upper = np.array([2.0, 5.0, 0.999, 2.0, 3.0], dtype=float)

    res = least_squares(residuals, x0=x0, bounds=(lower, upper), max_nfev=3000)
    p = res.x
    return SVIParams(a=float(p[0]), b=float(p[1]), rho=float(p[2]), m=float(p[3]), sigma=float(p[4]))


def build_iv_surface(
    spot: float,
    maturities: list[float],
    model,
    cfg: IVSurfaceConfig,
    is_call: bool = True,
) -> pd.DataFrame:
    """Build implied-vol surface table using Carr-Madan prices and BS inversion."""
    heston_qmc = load_heston_module()

    fft_cfg = heston_qmc.AnalyticalConfig()
    fft_cfg.fft_power = cfg.fft_power
    fft_cfg.fft_eta = cfg.fft_eta
    fft_cfg.fft_alpha = cfg.fft_alpha

    rows: list[dict[str, float]] = []
    for maturity in maturities:
        surface = heston_qmc.price_surface_carr_madan(float(spot), float(maturity), bool(is_call), model, fft_cfg)
        strikes = np.asarray(surface.strikes, dtype=float)
        prices = np.asarray(surface.prices, dtype=float)

        # Keep liquid region around spot for robust IV inversion.
        moneyness = strikes / max(1e-12, spot)
        mask = (moneyness >= 0.6) & (moneyness <= 1.4)
        strikes = strikes[mask]
        prices = prices[mask]

        if strikes.size > cfg.max_strikes_per_maturity:
            idx = np.linspace(0, strikes.size - 1, cfg.max_strikes_per_maturity).astype(int)
            strikes = strikes[idx]
            prices = prices[idx]

        for k, px in zip(strikes, prices):
            iv = implied_volatility(
                market_price=float(px),
                spot=float(spot),
                strike=float(k),
                maturity=float(maturity),
                rate=float(model.rate),
                option_type="call" if is_call else "put",
            )
            if np.isfinite(iv):
                rows.append(
                    {
                        "maturity": float(maturity),
                        "strike": float(k),
                        "log_moneyness": float(np.log(max(1e-12, k / spot))),
                        "price": float(px),
                        "implied_vol": float(iv),
                    }
                )

    return pd.DataFrame(rows)


def fit_svi_surface(surface: pd.DataFrame, spot: float, rate: float) -> pd.DataFrame:
    """Fit SVI parameters independently for each maturity slice."""
    rows: list[dict[str, float]] = []
    for maturity, sub in surface.groupby("maturity", sort=True):
        maturity_f = float(np.real(np.asarray(maturity, dtype=np.complex128).item()))
        strikes = sub["strike"].to_numpy(dtype=float)
        ivs = sub["implied_vol"].to_numpy(dtype=float)
        fwd = float(spot * np.exp(rate * maturity_f))
        params = fit_svi_slice(strikes, ivs, maturity_f, fwd)
        rows.append(
            {
                "maturity": maturity_f,
                "svi_a": params.a,
                "svi_b": params.b,
                "svi_rho": params.rho,
                "svi_m": params.m,
                "svi_sigma": params.sigma,
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build implied-vol surface from Carr-Madan prices and fit SVI slices")
    parser.add_argument("--out-file", type=Path, default=Path("output") / "iv_surface.csv")
    parser.add_argument("--svi-file", type=Path, default=Path("output") / "iv_surface_svi_params.csv")
    parser.add_argument("--spot", type=float, default=100.0)
    parser.add_argument("--rate", type=float, default=0.02)
    parser.add_argument("--maturities", type=str, default="0.05,0.1,0.25,0.5,1.0")
    parser.add_argument("--fft-power", type=int, default=11)
    parser.add_argument("--fft-eta", type=float, default=0.2)
    parser.add_argument("--fft-alpha", type=float, default=1.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    heston_qmc = load_heston_module()

    model = heston_qmc.HestonParams()
    model.kappa = 2.0
    model.theta = 0.04
    model.sigma = 0.5
    model.rho = -0.7
    model.v0 = 0.04
    model.rate = float(args.rate)

    maturities = [float(x.strip()) for x in args.maturities.split(",") if x.strip()]
    cfg = IVSurfaceConfig(fft_power=int(args.fft_power), fft_eta=float(args.fft_eta), fft_alpha=float(args.fft_alpha))

    surface = build_iv_surface(float(args.spot), maturities, model, cfg, is_call=True)
    svi = fit_svi_surface(surface, spot=float(args.spot), rate=float(args.rate))

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    surface.to_csv(args.out_file, index=False)
    svi.to_csv(args.svi_file, index=False)

    print(f"Saved IV surface: {args.out_file}")
    print(f"Saved SVI params: {args.svi_file}")


if __name__ == "__main__":
    main()
