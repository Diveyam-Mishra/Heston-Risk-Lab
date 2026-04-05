from __future__ import annotations

import argparse
import importlib
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable
from typing import cast

import numpy as np
import pandas as pd

try:
    from bootstrap import BootstrapMethod, bootstrap_cumulative_shocks
    from data_pipeline import ensure_all_regime_return_files
except ModuleNotFoundError:  # pragma: no cover - import path depends on invocation style
    from python.bootstrap import BootstrapMethod, bootstrap_cumulative_shocks
    from python.data_pipeline import ensure_all_regime_return_files


def load_heston_module():
    try:
        return importlib.import_module("heston_qmc")
    except ModuleNotFoundError:
        import sys

        root = Path(__file__).resolve().parents[1]
        candidates = [
            root / "build" / "Release",
            root / "build" / "Debug",
            root / "build",
        ]
        for path in candidates:
            if path.exists():
                sys.path.insert(0, str(path))
        return importlib.import_module("heston_qmc")

_heston_qmc = None


def _get_heston_module():
    global _heston_qmc
    if _heston_qmc is None:
        _heston_qmc = load_heston_module()
    return _heston_qmc


@dataclass
class StressConfig:
    base_spot: float = 100.0
    strike: float = 100.0
    maturities_days: tuple[int, ...] = (5, 10, 21)
    scenarios: int = 200
    horizon_days: int = 10
    spot_grid: tuple[float, ...] = (0.80, 0.90, 1.0, 1.1, 1.2)
    volume_grid: tuple[float, ...] = (0.7, 0.85, 1.0, 1.2, 1.4)
    bootstrap_method: BootstrapMethod = "iid"
    block_size: int = 5
    auto_block_length: bool = True
    num_paths: int = 10000
    num_steps: int = 48
    num_batches: int = 6
    pricing_engine: str = "cos"
    fast_mode: bool = False
    max_runtime_seconds: int = 0
    heartbeat_secs: int = 15


def load_returns(csv_path: Path) -> np.ndarray:
    """Load return vector from a regime CSV using common return-column aliases."""
    frame = pd.read_csv(csv_path)
    candidates = ["return", "returns", "ret", "daily_return"]
    for col in candidates:
        if col in frame.columns:
            data = frame[col].astype(float).to_numpy()
            return data[np.isfinite(data)]
    raise ValueError(f"No return column found in {csv_path}. Expected one of {candidates}")


def make_pricers(stress: StressConfig, seed: int = 42):
    """Construct baseline Heston model and simulation config used by selected pricing engine."""
    hqmc = _get_heston_module()
    model = hqmc.HestonParams()
    model.kappa = 2.0
    model.theta = 0.04
    model.sigma = 0.5
    model.rho = -0.7
    model.v0 = 0.04
    model.rate = 0.01

    cfg = hqmc.SimulationConfig()
    cfg.num_paths = stress.num_paths
    cfg.num_steps = stress.num_steps
    cfg.num_batches = stress.num_batches
    cfg.seed = seed
    cfg.use_antithetic = True

    return model, cfg


def _instability_agg(group: pd.DataFrame) -> pd.Series:
    out: dict[str, float] = {}
    greek_cols = ["delta", "gamma", "vega", "vanna", "volga", "charm"]

    for key in greek_cols:
        values = group[key].to_numpy(dtype=float)
        diffs = np.abs(np.diff(values)) if len(values) > 1 else np.array([0.0])
        out[f"{key}_instability"] = float(np.max(diffs))
        out[f"{key}_sign_flip"] = float(np.any(np.diff(np.sign(values)) != 0))
        out[f"max_abs_{key}"] = float(np.max(np.abs(values)))

    return pd.Series(out)


def _compute_greeks_from_surface(surface: pd.DataFrame) -> pd.DataFrame:
    enriched_parts: list[pd.DataFrame] = []

    for _, sub in surface.groupby(["regime", "maturity_days", "shock"], sort=False):
        pivot = (
            sub.pivot_table(index="volume_mult", columns="spot_mult", values="price", aggfunc="mean")
            .sort_index()
            .sort_index(axis=1)
        )

        vol_axis = pivot.index.to_numpy(dtype=float)
        spot_mult_axis = pivot.columns.to_numpy(dtype=float)
        spot_axis = (
            sub.groupby("spot_mult", as_index=True)["spot"]
            .mean()
            .reindex(spot_mult_axis)
            .to_numpy(dtype=float)
        )

        z = pd.DataFrame(pivot).interpolate(axis=0, limit_direction="both").interpolate(axis=1, limit_direction="both").to_numpy(dtype=float)

        if len(vol_axis) >= 2 and len(spot_axis) >= 2:
            dV_dvol, dV_dspot = np.gradient(z, vol_axis, spot_axis, edge_order=1)
            gamma = np.gradient(dV_dspot, spot_axis, axis=1, edge_order=1)
            volga = np.gradient(dV_dvol, vol_axis, axis=0, edge_order=1)
            vanna = np.gradient(dV_dspot, vol_axis, axis=0, edge_order=1)
            dV_dspot = np.asarray(dV_dspot, dtype=float)
            dV_dvol = np.asarray(dV_dvol, dtype=float)
            gamma = np.asarray(gamma, dtype=float)
            volga = np.asarray(volga, dtype=float)
            vanna = np.asarray(vanna, dtype=float)
        else:
            dV_dspot = np.zeros_like(z)
            dV_dvol = np.zeros_like(z)
            gamma = np.zeros_like(z)
            volga = np.zeros_like(z)
            vanna = np.zeros_like(z)

        grid_rows: list[dict[str, float]] = []
        for i, v_mult in enumerate(vol_axis):
            for j, s_mult in enumerate(spot_mult_axis):
                grid_rows.append(
                    {
                        "volume_mult": float(v_mult),
                        "spot_mult": float(s_mult),
                        "delta": float(dV_dspot[i, j]),
                        "gamma": float(gamma[i, j]),
                        "vega": float(dV_dvol[i, j]),
                        "vanna": float(vanna[i, j]),
                        "volga": float(volga[i, j]),
                    }
                )

        greek_grid = pd.DataFrame(grid_rows)
        merged = sub.merge(greek_grid, on=["volume_mult", "spot_mult"], how="left")
        enriched_parts.append(merged)

    out = pd.concat(enriched_parts, ignore_index=True)
    out["charm"] = 0.0

    for _, sub in out.groupby(["regime", "shock", "volume_mult", "spot_mult"], sort=False):
        idx = sub.sort_values("maturity_days").index
        t = out.loc[idx, "maturity_days"].to_numpy(dtype=float) / 252.0
        d = out.loc[idx, "delta"].to_numpy(dtype=float)

        if len(t) >= 2 and np.ptp(t) > 1e-12:
            charm = np.gradient(d, t, edge_order=1)
        else:
            charm = np.zeros(len(t), dtype=float)

        out.loc[idx, "charm"] = charm

    return out


def stress_surface(returns: Iterable[float], tag: str, out_dir: Path, stress: StressConfig) -> pd.DataFrame:
    """Generate stressed price/Greeks surface and instability summaries for one regime."""
    model, cfg = make_pricers(stress, seed=42)
    hqmc = _get_heston_module()
    option = hqmc.OptionParams()
    option.strike = stress.strike
    option.is_call = True

    returns_np = np.array(list(returns), dtype=float)
    shocks, inferred_block = bootstrap_cumulative_shocks(
        returns=returns_np,
        horizon_days=stress.horizon_days,
        scenarios=stress.scenarios,
        method=stress.bootstrap_method,
        seed=123,
        block_size=stress.block_size,
        auto_block_length=stress.auto_block_length,
    )

    rows: list[dict] = []
    start_time = time.perf_counter()
    last_heartbeat = start_time
    total_prices = (
        len(stress.maturities_days)
        * len(shocks)
        * len(stress.spot_grid)
        * len(stress.volume_grid)
    )
    completed_prices = 0

    print(
        f"[{tag}] pricing calls={total_prices} "
        f"(maturities={len(stress.maturities_days)}, shocks={len(shocks)}, "
        f"spot={len(stress.spot_grid)}, volume={len(stress.volume_grid)})"
    )

    def check_time_budget() -> None:
        if stress.max_runtime_seconds > 0:
            elapsed = time.perf_counter() - start_time
            if elapsed >= stress.max_runtime_seconds:
                raise TimeoutError(
                    f"Stress runtime exceeded {stress.max_runtime_seconds}s for regime={tag}. "
                    "Lower scenarios/paths or use a lighter quality profile."
                )

    def maybe_heartbeat() -> None:
        nonlocal last_heartbeat
        if stress.heartbeat_secs <= 0:
            return
        now = time.perf_counter()
        if now - last_heartbeat < stress.heartbeat_secs:
            return

        elapsed = now - start_time
        pct = (100.0 * completed_prices / total_prices) if total_prices > 0 else 100.0
        if completed_prices > 0 and elapsed > 0:
            remaining = max(0, total_prices - completed_prices)
            rate = completed_prices / elapsed
            eta = remaining / rate if rate > 1e-12 else float("inf")
            eta_str = f"{eta:.1f}s" if np.isfinite(eta) else "n/a"
        else:
            eta_str = "n/a"

        print(
            f"[{tag}] progress {completed_prices}/{total_prices} ({pct:.1f}%) "
            f"elapsed={elapsed:.1f}s eta={eta_str}"
        )
        last_heartbeat = now

    for maturity_days in stress.maturities_days:
        check_time_budget()
        option.maturity = maturity_days / 252.0

        for shock in shocks:
            check_time_budget()
            shocked_spot = stress.base_spot * float(shock)
            for s_mult in stress.spot_grid:
                check_time_budget()
                option.spot = shocked_spot * s_mult

                for v_mult in stress.volume_grid:
                    check_time_budget()
                    stressed_model = hqmc.HestonParams()
                    stressed_model.kappa = model.kappa
                    stressed_model.theta = model.theta * v_mult
                    stressed_model.sigma = model.sigma * np.sqrt(v_mult)
                    stressed_model.rho = model.rho
                    stressed_model.v0 = model.v0 * v_mult
                    stressed_model.rate = model.rate

                    if stress.pricing_engine == "cos":
                        px = float(hqmc.price_option_cos(option, stressed_model, 160))
                        se = float("nan")
                    else:
                        price = hqmc.price_option_qmc(option, stressed_model, cfg)
                        px = float(price.price)
                        se = float(price.std_error)

                    rows.append(
                        {
                            "regime": tag,
                            "maturity_days": maturity_days,
                            "shock": float(shock),
                            "spot_mult": s_mult,
                            "volume_mult": v_mult,
                            "spot": option.spot,
                            "price": px,
                            "stderr": se,
                            "pricing_engine": stress.pricing_engine,
                            "bootstrap_method": stress.bootstrap_method,
                            "effective_block_size": float(inferred_block) if inferred_block is not None else np.nan,
                        }
                    )
                    completed_prices += 1
                    maybe_heartbeat()

    surface = _compute_greeks_from_surface(pd.DataFrame(rows))

    instability = (
        surface.sort_values(["maturity_days", "volume_mult", "shock", "spot_mult"])
        .groupby(["regime", "maturity_days", "volume_mult", "shock"], as_index=False)
        .apply(_instability_agg)
    )

    summary = (
        instability.groupby(["regime", "maturity_days", "volume_mult"], as_index=False)
        .agg(
            median_gamma_instability=("gamma_instability", "median"),
            p95_gamma_instability=("gamma_instability", lambda x: np.quantile(x, 0.95)),
            p95_vanna_instability=("vanna_instability", lambda x: np.quantile(x, 0.95)),
            p95_volga_instability=("volga_instability", lambda x: np.quantile(x, 0.95)),
            p95_charm_instability=("charm_instability", lambda x: np.quantile(x, 0.95)),
            gamma_sign_flip_prob=("gamma_sign_flip", "mean"),
            vanna_sign_flip_prob=("vanna_sign_flip", "mean"),
            p99_abs_gamma=("max_abs_gamma", lambda x: np.quantile(x, 0.99)),
            p99_abs_vanna=("max_abs_vanna", lambda x: np.quantile(x, 0.99)),
            p99_abs_volga=("max_abs_volga", lambda x: np.quantile(x, 0.99)),
            p99_abs_charm=("max_abs_charm", lambda x: np.quantile(x, 0.99)),
        )
    )

    near_expiry_days = min(stress.maturities_days)
    near_expiry = instability[instability["maturity_days"] == near_expiry_days].copy()
    near_expiry_summary = (
        near_expiry.groupby(["regime", "volume_mult"], as_index=False)
        .agg(
            near_expiry_p95_gamma_instability=("gamma_instability", lambda x: np.quantile(x, 0.95)),
            near_expiry_p95_vanna_instability=("vanna_instability", lambda x: np.quantile(x, 0.95)),
            near_expiry_p95_volga_instability=("volga_instability", lambda x: np.quantile(x, 0.95)),
            near_expiry_gamma_flip_prob=("gamma_sign_flip", "mean"),
            near_expiry_vanna_flip_prob=("vanna_sign_flip", "mean"),
            near_expiry_p99_abs_gamma=("max_abs_gamma", lambda x: np.quantile(x, 0.99)),
            near_expiry_p99_abs_vanna=("max_abs_vanna", lambda x: np.quantile(x, 0.99)),
            near_expiry_p99_abs_volga=("max_abs_volga", lambda x: np.quantile(x, 0.99)),
        )
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    surface.to_csv(out_dir / f"surface_{tag}.csv", index=False)
    instability.to_csv(out_dir / f"instability_pathwise_{tag}.csv", index=False)
    summary.to_csv(out_dir / f"gamma_instability_{tag}.csv", index=False)
    near_expiry_summary.to_csv(out_dir / f"near_expiry_scorecard_{tag}.csv", index=False)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stress-test Heston QMC engine with historical bootstrapped regimes")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing return CSV files")
    parser.add_argument("--out-dir", type=Path, default=Path("output"), help="Directory for CSV outputs")
    parser.add_argument("--scenarios", type=int, default=200, help="Bootstrap scenario count per regime")
    parser.add_argument("--horizon-days", type=int, default=10, help="Bootstrap horizon in trading days")
    parser.add_argument(
        "--bootstrap-method",
        type=str,
        choices=["iid", "moving_block", "circular_block", "stationary"],
        default="stationary",
        help="Bootstrap mode for return resampling",
    )
    parser.add_argument("--block-size", type=int, default=5, help="Block size for non-iid bootstrap modes")
    parser.add_argument(
        "--auto-block-length",
        action="store_true",
        help="Infer block size from return autocorrelation (non-iid modes)",
    )
    parser.add_argument(
        "--auto-download-data",
        action="store_true",
        help="Download/update regime return CSVs with yfinance before running stress tests",
    )
    parser.add_argument(
        "--price-mode",
        type=str,
        choices=["adj_close", "close"],
        default="adj_close",
        help="Use adjusted close (recommended) or raw close during auto-download",
    )
    parser.add_argument("--num-paths", type=int, default=10000, help="QMC path count per pricing call (QMC mode only)")
    parser.add_argument("--num-steps", type=int, default=48, help="Time steps per path (QMC mode only)")
    parser.add_argument("--num-batches", type=int, default=6, help="Randomized QMC batches (QMC mode only)")
    parser.add_argument(
        "--pricing-engine",
        type=str,
        choices=["cos", "qmc"],
        default="cos",
        help="Pricing backend for vanilla stress repricing",
    )
    parser.add_argument("--fast-mode", action="store_true", help="Use compact grid/maturity settings for quick runs")
    parser.add_argument("--max-runtime-seconds", type=int, default=0, help="Optional stress runtime cap (0 disables)")
    parser.add_argument("--heartbeat-secs", type=int, default=15, help="Progress heartbeat interval in seconds (0 disables)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    stress = StressConfig(
        scenarios=args.scenarios,
        horizon_days=args.horizon_days,
        bootstrap_method=cast(BootstrapMethod, args.bootstrap_method),
        block_size=args.block_size,
        auto_block_length=args.auto_block_length,
        num_paths=args.num_paths,
        num_steps=args.num_steps,
        num_batches=args.num_batches,
        pricing_engine=args.pricing_engine,
        fast_mode=args.fast_mode,
        max_runtime_seconds=args.max_runtime_seconds,
        heartbeat_secs=args.heartbeat_secs,
    )

    if stress.fast_mode:
        stress.maturities_days = (5,)
        stress.spot_grid = (0.9, 1.0, 1.1)
        stress.volume_grid = (0.85, 1.0, 1.2)

    if args.auto_download_data:
        ensure_all_regime_return_files(args.data_dir, price_mode=args.price_mode)

    regime_aliases = {
        "2008": "gfc_2008",
        "2020_march": "covid_march_2020",
    }
    regime_files: dict[str, Path] = {}
    for csv_path in sorted(args.data_dir.glob("sp500_*_returns.csv")):
        name = csv_path.name.removeprefix("sp500_").removesuffix("_returns.csv")
        if name == "full":
            continue
        canonical = regime_aliases.get(name, name) or name
        if canonical in regime_files:
            existing = regime_files[canonical]
            if len(csv_path.name) > len(existing.name):
                regime_files[canonical] = csv_path
        else:
            regime_files[canonical] = csv_path

    if not regime_files:
        raise FileNotFoundError("No regime return files found. Run download_data.py first.")

    all_summaries = []
    print(f"Discovered {len(regime_files)} regime files: {', '.join(sorted(regime_files.keys()))}")
    for tag, csv_path in regime_files.items():
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing data file: {csv_path}")
        returns = load_returns(csv_path)
        print(f"Running regime '{tag}' from {csv_path.name} with {len(returns)} return observations")
        summary = stress_surface(returns, tag, args.out_dir, stress)
        all_summaries.append(summary)

    final = pd.concat(all_summaries, ignore_index=True)
    final.to_csv(args.out_dir / "gamma_instability_summary.csv", index=False)

    metadata = {
        "config": asdict(stress),
        "bootstrap_method": stress.bootstrap_method,
        "data_dir": str(args.data_dir),
        "out_dir": str(args.out_dir),
        "regime_count": len(regime_files),
        "regimes": ",".join(sorted(regime_files.keys())),
    }
    pd.DataFrame([metadata]).to_csv(args.out_dir / "run_metadata.csv", index=False)

    print("Stress test complete")
    print(f"Config: {asdict(stress)}")
    print(f"Summary saved to: {args.out_dir / 'gamma_instability_summary.csv'}")


if __name__ == "__main__":
    main()
