from __future__ import annotations

import argparse
from pathlib import Path

from data_pipeline import ensure_all_regime_return_files, summary_stats
from data_quality import generate_quality_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download S&P 500 return regimes via yfinance")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Output directory for CSV files")
    parser.add_argument(
        "--price-mode",
        type=str,
        choices=["adj_close", "close"],
        default="adj_close",
        help="Use adjusted close (recommended) or raw close for return generation",
    )
    parser.add_argument(
        "--skip-raw-mirror",
        action="store_true",
        help="Do not save the immutable raw price mirror CSV",
    )
    parser.add_argument(
        "--quality-report",
        type=Path,
        default=Path("output") / "data_quality_report.csv",
        help="Where to save the data quality report",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = ensure_all_regime_return_files(
        args.data_dir,
        price_mode=args.price_mode,
        also_write_raw_prices=not args.skip_raw_mirror,
    )

    print("Downloaded and saved:")
    for name, path in paths.items():
        print(f"- {name}: {path}")

    print("\nRegime stats:")
    regime_keys = sorted([k for k in paths.keys() if k not in {"full", "raw_prices"}])
    for regime_key in regime_keys:
        stats = summary_stats(paths[regime_key])
        print(
            f"- {regime_key}: obs={int(stats['obs'])}, mean={stats['mean']:.6f}, "
            f"std={stats['std']:.6f}, min={stats['min']:.6f}, max={stats['max']:.6f}"
        )

    report = generate_quality_report(args.data_dir, args.quality_report)
    print(f"\nData quality report saved: {args.quality_report}")
    print(report.head(len(report)).to_string(index=False))


if __name__ == "__main__":
    main()
