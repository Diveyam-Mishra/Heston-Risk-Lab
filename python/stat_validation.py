from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from typing import cast

from bootstrap import BootstrapMethod, bootstrap_cumulative_shocks


def _acf(x: np.ndarray, lag: int) -> float:
    if lag <= 0 or lag >= len(x):
        return 0.0
    y0 = x[:-lag] - np.mean(x[:-lag])
    y1 = x[lag:] - np.mean(x[lag:])
    denom = np.sqrt(np.dot(y0, y0) * np.dot(y1, y1))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(y0, y1) / denom)


def validate_regime(returns: np.ndarray, method: str, scenarios: int, horizon_days: int, seed: int) -> dict[str, float | str]:
    shocks, inferred_block = bootstrap_cumulative_shocks(
        returns=returns,
        horizon_days=horizon_days,
        scenarios=scenarios,
        method=cast(BootstrapMethod, method),
        seed=seed,
        auto_block_length=True,
    )

    orig_acf1 = _acf(returns, 1)
    orig_acf5 = _acf(returns, 5)

    synthetic = np.log(np.maximum(shocks, 1e-8))
    syn_acf1 = _acf(synthetic, 1)
    syn_acf5 = _acf(synthetic, min(5, max(1, len(synthetic) - 1)))

    ret_q01 = float(np.quantile(returns, 0.01))
    ret_q99 = float(np.quantile(returns, 0.99))
    syn_q01 = float(np.quantile(synthetic, 0.01))
    syn_q99 = float(np.quantile(synthetic, 0.99))

    return {
        "bootstrap_method": method,
        "effective_block_size": float(inferred_block) if inferred_block is not None else np.nan,
        "orig_acf_lag1": orig_acf1,
        "orig_acf_lag5": orig_acf5,
        "syn_acf_lag1": syn_acf1,
        "syn_acf_lag5": syn_acf5,
        "acf_lag1_abs_error": abs(orig_acf1 - syn_acf1),
        "acf_lag5_abs_error": abs(orig_acf5 - syn_acf5),
        "orig_q01": ret_q01,
        "orig_q99": ret_q99,
        "syn_q01": syn_q01,
        "syn_q99": syn_q99,
        "tail_q01_abs_error": abs(ret_q01 - syn_q01),
        "tail_q99_abs_error": abs(ret_q99 - syn_q99),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Statistical validation for bootstrap assumptions")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing regime return CSV files")
    parser.add_argument("--out-file", type=Path, default=Path("output") / "statistical_validation.csv")
    parser.add_argument("--scenarios", type=int, default=500)
    parser.add_argument("--horizon-days", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict[str, float | str]] = []

    for csv_path in sorted(args.data_dir.glob("sp500_*_returns.csv")):
        regime_name = csv_path.name.removeprefix("sp500_").removesuffix("_returns.csv")
        frame = pd.read_csv(csv_path)
        if "return" not in frame.columns:
            continue
        returns = frame["return"].to_numpy(dtype=float)
        returns = returns[np.isfinite(returns)]
        if len(returns) < 20:
            continue

        for method in ["iid", "moving_block", "circular_block", "stationary"]:
            row = validate_regime(returns, method, args.scenarios, args.horizon_days, args.seed)
            row["regime"] = regime_name
            rows.append(row)

    out = pd.DataFrame(rows)
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_file, index=False)
    print(f"Saved statistical validation: {args.out_file}")
    print(out.head(len(out)).to_string(index=False))


if __name__ == "__main__":
    main()
