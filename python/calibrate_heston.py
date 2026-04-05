from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from calibration import CalibrationConfig, calibrate_heston_to_market


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate Heston parameters to live option-chain market data")
    parser.add_argument("--ticker", type=str, default="SPY", help="Underlying ticker")
    parser.add_argument("--risk-free-rate", type=float, default=0.02, help="Constant risk-free rate")
    parser.add_argument("--max-expiries", type=int, default=3, help="Number of expiries to include")
    parser.add_argument("--max-strikes", type=int, default=8, help="Strikes per expiry")
    parser.add_argument("--num-paths", type=int, default=15000, help="QMC paths per calibration pricing call")
    parser.add_argument("--num-steps", type=int, default=64, help="QMC time steps per path")
    parser.add_argument("--num-batches", type=int, default=6, help="Randomized QMC batches")
    parser.add_argument("--initial-samples", type=int, default=120, help="Random initial parameter samples")
    parser.add_argument("--refine-steps", type=int, default=80, help="Local random refinement steps")
    parser.add_argument("--max-runtime-seconds", type=int, default=0, help="Optional calibration time cap (0 disables)")
    parser.add_argument("--progress-every", type=int, default=10, help="Print calibration progress every N iterations")
    parser.add_argument("--out-dir", type=Path, default=Path("output"), help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = CalibrationConfig(
        ticker=args.ticker,
        risk_free_rate=args.risk_free_rate,
        max_expiries=args.max_expiries,
        max_strikes_per_expiry=args.max_strikes,
        num_paths=args.num_paths,
        num_steps=args.num_steps,
        num_batches=args.num_batches,
        initial_samples=args.initial_samples,
        refine_steps=args.refine_steps,
        max_runtime_seconds=args.max_runtime_seconds,
        progress_every=args.progress_every,
    )

    params, fitted_df, spot = calibrate_heston_to_market(cfg)

    with (out_dir / "heston_calibration_params.json").open("w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)

    fitted_df.to_csv(out_dir / "heston_calibration_points.csv", index=False)

    summary = pd.DataFrame(
        [
            {
                "ticker": cfg.ticker,
                "spot": spot,
                "points": len(fitted_df),
                "mae": float(fitted_df["abs_error"].mean()),
                "rmse": float(((fitted_df["model_price"] - fitted_df["mid"]) ** 2).mean() ** 0.5),
                "objective": params["objective"],
            }
        ]
    )
    summary.to_csv(out_dir / "heston_calibration_summary.csv", index=False)

    print(f"Calibration complete for {cfg.ticker}")
    print(f"Saved: {out_dir / 'heston_calibration_params.json'}")
    print(f"Saved: {out_dir / 'heston_calibration_points.csv'}")
    print(f"Saved: {out_dir / 'heston_calibration_summary.csv'}")


if __name__ == "__main__":
    main()
