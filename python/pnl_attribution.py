from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from portfolio_risk import PortfolioRiskConfig, aggregate_portfolio_risk, load_positions
except ModuleNotFoundError:  # pragma: no cover - import path depends on invocation style
    from python.portfolio_risk import PortfolioRiskConfig, aggregate_portfolio_risk, load_positions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Greek-based PnL attribution from stress surface")
    parser.add_argument("--surface-file", type=Path, default=Path("output") / "surface_gfc_2008.csv")
    parser.add_argument("--out-file", type=Path, default=Path("output") / "pnl_attribution.csv")
    parser.add_argument("--positions-file", type=Path, default=None, help="Optional CSV with instrument,quantity,spot columns")
    parser.add_argument(
        "--portfolio-out-file",
        type=Path,
        default=Path("output") / "portfolio_risk.csv",
        help="Scenario-level portfolio PnL and book Greek aggregates",
    )
    parser.add_argument(
        "--portfolio-summary-file",
        type=Path,
        default=Path("output") / "portfolio_risk_summary.csv",
        help="Regime-level VaR/CVaR and aggregated Greek summary",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.surface_file.exists():
        raise FileNotFoundError(f"Missing surface file: {args.surface_file}")

    df = pd.read_csv(args.surface_file)

    base_spot = float(df["spot"].median())
    shock_ds = df["spot"] - base_spot
    shock_dv = df["volume_mult"] - 1.0
    dt = -df["maturity_days"] / 252.0

    df["pnl_delta"] = df["delta"] * shock_ds
    df["pnl_gamma"] = 0.5 * df["gamma"] * (shock_ds**2)
    df["pnl_vega"] = df["vega"] * shock_dv
    df["pnl_vanna"] = df["vanna"] * shock_ds * shock_dv
    df["pnl_volga"] = 0.5 * df["volga"] * (shock_dv**2)
    df["pnl_charm"] = df["charm"] * dt

    pnl_cols = ["pnl_delta", "pnl_gamma", "pnl_vega", "pnl_vanna", "pnl_volga", "pnl_charm"]
    summary = (
        df[pnl_cols]
        .agg(["mean", "median", "std", lambda x: np.quantile(x, 0.05), lambda x: np.quantile(x, 0.95)])
        .T.reset_index()
    )
    summary.columns = ["component", "mean", "median", "std", "q05", "q95"]

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_file, index=False)

    positions = load_positions(args.positions_file)
    portfolio_scenarios, portfolio_summary = aggregate_portfolio_risk(
        surface=df,
        positions=positions,
        cfg=PortfolioRiskConfig(var_levels=(0.95, 0.99)),
    )
    args.portfolio_out_file.parent.mkdir(parents=True, exist_ok=True)
    portfolio_scenarios.to_csv(args.portfolio_out_file, index=False)
    portfolio_summary.to_csv(args.portfolio_summary_file, index=False)

    print(f"Saved PnL attribution: {args.out_file}")
    print(f"Saved portfolio scenario risk: {args.portfolio_out_file}")
    print(f"Saved portfolio risk summary: {args.portfolio_summary_file}")
    print(summary.to_string(index=False))
    print(portfolio_summary.to_string(index=False))


if __name__ == "__main__":
    main()
