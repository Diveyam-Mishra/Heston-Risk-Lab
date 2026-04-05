from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _find_return_column(frame: pd.DataFrame) -> str:
    for col in ["return", "returns", "ret", "daily_return"]:
        if col in frame.columns:
            return col
    raise ValueError("No return-like column found")


def quality_report_for_csv(csv_path: Path, zscore_threshold: float = 4.0) -> dict[str, float | str]:
    frame = pd.read_csv(csv_path)
    ret_col = _find_return_column(frame)
    returns = frame[ret_col].astype(float)

    obs = int(len(frame))
    missing = int(frame[ret_col].isna().sum())
    finite = bool(np.isfinite(returns.to_numpy(dtype=float)).all())

    if "date" in frame.columns:
        ts = pd.to_datetime(frame["date"], utc=True, errors="coerce")
        invalid_dates = int(ts.isna().sum())
        duplicate_dates = int(ts.duplicated().sum())
        stale_gaps = int((ts.sort_values().diff().dt.days.fillna(1) > 3).sum())
    else:
        invalid_dates = -1
        duplicate_dates = -1
        stale_gaps = -1

    mu = float(returns.mean()) if obs else 0.0
    sd = float(returns.std(ddof=0)) if obs else 0.0
    if sd > 1e-12:
        z = (returns - mu) / sd
        outliers = int((z.abs() > zscore_threshold).sum())
    else:
        outliers = 0

    return {
        "file": str(csv_path),
        "observations": float(obs),
        "missing_returns": float(missing),
        "finite_returns": float(1 if finite else 0),
        "invalid_dates": float(invalid_dates),
        "duplicate_dates": float(duplicate_dates),
        "stale_gaps_gt_3d": float(stale_gaps),
        "mean": mu,
        "std": sd,
        "min": float(returns.min()) if obs else 0.0,
        "max": float(returns.max()) if obs else 0.0,
        "zscore_outliers": float(outliers),
    }


def generate_quality_report(data_dir: Path, out_file: Path) -> pd.DataFrame:
    csvs = sorted([p for p in data_dir.glob("*.csv") if "returns" in p.name])
    rows = [quality_report_for_csv(path) for path in csvs]
    report = pd.DataFrame(rows)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out_file, index=False)
    return report
