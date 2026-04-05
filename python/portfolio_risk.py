from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from var_cvar import compute_cvar, compute_var
except ModuleNotFoundError:  # pragma: no cover - import path depends on invocation style
    from python.var_cvar import compute_cvar, compute_var


@dataclass(frozen=True)
class PortfolioRiskConfig:
    var_levels: tuple[float, ...] = (0.95, 0.99)


def load_positions(positions_file: Path | None) -> pd.DataFrame:
    """Load positions with required columns: instrument, quantity, spot."""
    if positions_file is None:
        return pd.DataFrame(
            [{"instrument": "default_book", "quantity": 1.0, "spot": 100.0}]
        )

    frame = pd.read_csv(positions_file)
    required = {"instrument", "quantity", "spot"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"positions file missing required columns: {missing}")

    out = frame.copy()
    out["quantity"] = out["quantity"].astype(float)
    out["spot"] = out["spot"].astype(float)
    out = out[np.isfinite(out["quantity"]) & np.isfinite(out["spot"])].copy()
    if out.empty:
        raise ValueError("positions file has no valid rows")
    return out


def _nearest_to_one(values: pd.Series) -> float:
    uniq = np.array(sorted(values.dropna().unique()), dtype=float)
    if uniq.size == 0:
        return 1.0
    return float(uniq[np.argmin(np.abs(uniq - 1.0))])


def _baseline_surface_rows(surface: pd.DataFrame) -> pd.DataFrame:
    """Select one representative grid slice for scenario-level aggregation."""
    target_spot_mult = _nearest_to_one(surface["spot_mult"])
    out = surface[np.isclose(surface["spot_mult"], target_spot_mult, atol=1e-8)].copy()
    if out.empty:
        out = surface.copy()
    return out


def aggregate_portfolio_risk(
    surface: pd.DataFrame,
    positions: pd.DataFrame,
    cfg: PortfolioRiskConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate instrument-level Greeks and scenario PnL into book-level risk outputs."""
    risk_cfg = cfg or PortfolioRiskConfig()
    required_surface = {
        "regime",
        "shock",
        "spot",
        "volume_mult",
        "delta",
        "gamma",
        "vega",
        "vanna",
        "volga",
        "charm",
    }
    missing_surface = sorted(required_surface - set(surface.columns))
    if missing_surface:
        raise ValueError(f"surface is missing required columns: {missing_surface}")

    rows = _baseline_surface_rows(surface)
    out_rows: list[pd.DataFrame] = []

    for _, pos in positions.iterrows():
        quantity = float(pos["quantity"])
        base_spot = float(pos["spot"])
        instrument = str(pos["instrument"])

        pos_rows = rows.copy()
        shock_ds = base_spot * (pos_rows["shock"].to_numpy(dtype=float) - 1.0)
        shock_dv = pos_rows["volume_mult"].to_numpy(dtype=float) - 1.0
        dt = -pos_rows.get("maturity_days", pd.Series(0.0, index=pos_rows.index)).to_numpy(dtype=float) / 252.0

        pos_rows["book_delta"] = quantity * pos_rows["delta"].to_numpy(dtype=float)
        pos_rows["book_gamma"] = quantity * pos_rows["gamma"].to_numpy(dtype=float)
        pos_rows["book_vega"] = quantity * pos_rows["vega"].to_numpy(dtype=float)

        pnl_delta = quantity * pos_rows["delta"].to_numpy(dtype=float) * shock_ds
        pnl_gamma = 0.5 * quantity * pos_rows["gamma"].to_numpy(dtype=float) * (shock_ds**2)
        pnl_vega = quantity * pos_rows["vega"].to_numpy(dtype=float) * shock_dv
        pnl_vanna = quantity * pos_rows["vanna"].to_numpy(dtype=float) * shock_ds * shock_dv
        pnl_volga = 0.5 * quantity * pos_rows["volga"].to_numpy(dtype=float) * (shock_dv**2)
        pnl_charm = quantity * pos_rows["charm"].to_numpy(dtype=float) * dt

        pos_rows["instrument"] = instrument
        pos_rows["pnl_total"] = pnl_delta + pnl_gamma + pnl_vega + pnl_vanna + pnl_volga + pnl_charm
        out_rows.append(pos_rows)

    expanded = pd.concat(out_rows, ignore_index=True)

    grouped = (
        expanded.groupby(["regime", "shock", "volume_mult"], as_index=False)
        .agg(
            pnl_total=("pnl_total", "sum"),
            book_delta=("book_delta", "sum"),
            book_gamma=("book_gamma", "sum"),
            book_vega=("book_vega", "sum"),
        )
        .sort_values(["regime", "shock", "volume_mult"])
    )

    summary_rows: list[dict[str, float | str]] = []
    for regime, sub in grouped.groupby("regime", sort=False):
        pnl = sub["pnl_total"].to_numpy(dtype=float)
        row: dict[str, float | str] = {
            "regime": str(regime),
            "mean_pnl": float(np.mean(pnl)),
            "std_pnl": float(np.std(pnl, ddof=0)),
            "book_delta_mean": float(sub["book_delta"].mean()),
            "book_gamma_mean": float(sub["book_gamma"].mean()),
            "book_vega_mean": float(sub["book_vega"].mean()),
        }
        for level in risk_cfg.var_levels:
            pct = int(round(level * 100))
            row[f"var_{pct}"] = compute_var(pnl, confidence=level)
            row[f"cvar_{pct}"] = compute_cvar(pnl, confidence=level)
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    return grouped.reset_index(drop=True), summary.reset_index(drop=True)
