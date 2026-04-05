from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate markdown risk memo from output artifacts")
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    parser.add_argument("--memo-file", type=Path, default=Path("output") / "risk_memo.md")
    return parser.parse_args()


def _safe_read(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def main() -> None:
    args = parse_args()

    stat = _safe_read(args.out_dir / "statistical_validation.csv")
    bench = _safe_read(args.out_dir / "benchmark_runtime.csv")
    pnl = _safe_read(args.out_dir / "pnl_attribution.csv")
    summary = _safe_read(args.out_dir / "gamma_instability_summary.csv")

    lines: list[str] = []
    lines.append("# Quant Risk Memo")
    lines.append("")
    lines.append("## Key Findings")

    if not summary.empty and "p95_gamma_instability" in summary.columns:
        top = summary.sort_values("p95_gamma_instability", ascending=False).head(3)
        for _, row in top.iterrows():
            lines.append(
                f"- High gamma-instability regime: {row.get('regime', 'n/a')} maturity={row.get('maturity_days', 'n/a')}d volume_mult={row.get('volume_mult', 'n/a')} p95_gamma={row.get('p95_gamma_instability', 'n/a'):.6f}"
            )

    if not pnl.empty:
        top_pnl = pnl.sort_values("std", ascending=False).head(3)
        lines.append("")
        lines.append("## PnL Drivers")
        for _, row in top_pnl.iterrows():
            lines.append(
                f"- {row['component']}: std={row['std']:.6f}, q05={row['q05']:.6f}, q95={row['q95']:.6f}"
            )

    if not stat.empty:
        lines.append("")
        lines.append("## Statistical Validation")
        best = stat.sort_values("acf_lag1_abs_error").head(3)
        for _, row in best.iterrows():
            lines.append(
                f"- {row['regime']} / {row['bootstrap_method']}: acf_lag1_err={row['acf_lag1_abs_error']:.4f}, tail_q01_err={row['tail_q01_abs_error']:.4f}"
            )

    if not bench.empty:
        lines.append("")
        lines.append("## Runtime")
        for _, row in bench.iterrows():
            lines.append(f"- {row['preset']}: {row['elapsed_seconds']:.2f}s (exit={int(row['exit_code'])})")

    lines.append("")
    lines.append("## Hedge Ideas")
    lines.append("- Reduce near-expiry gamma concentration by spreading strikes and extending tenor.")
    lines.append("- Cap vanna/volga tail exposure via volatility overlays during stressed regimes.")
    lines.append("- Rebalance hedges when sign-flip probabilities in scorecards exceed desk threshold.")

    args.memo_file.parent.mkdir(parents=True, exist_ok=True)
    args.memo_file.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved risk memo: {args.memo_file}")


if __name__ == "__main__":
    main()
