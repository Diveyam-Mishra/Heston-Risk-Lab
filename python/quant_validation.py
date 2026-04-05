from __future__ import annotations

import argparse
import importlib
import math
import sys
from pathlib import Path

import pandas as pd

try:
    from bs_utils import black_scholes_price
except ModuleNotFoundError:  # pragma: no cover - import path depends on invocation style
    from python.bs_utils import black_scholes_price


def load_heston_module():
    try:
        return importlib.import_module("heston_qmc")
    except ModuleNotFoundError:
        root = Path(__file__).resolve().parents[1]
        for path in [root / "build" / "Release", root / "build" / "Debug", root / "build"]:
            if path.exists():
                sys.path.insert(0, str(path))
        return importlib.import_module("heston_qmc")


def _parse_path_ladder(value: str) -> list[int]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    ladder = sorted({max(50, int(p)) for p in parts})
    if not ladder:
        raise ValueError("Path ladder is empty")
    return ladder


def _option_grid() -> list[dict[str, float | bool | str]]:
    return [
        {"label": "atm_3m_call", "spot": 100.0, "strike": 100.0, "maturity": 0.25, "is_call": True},
        {"label": "otm_6m_call", "spot": 100.0, "strike": 110.0, "maturity": 0.5, "is_call": True},
        {"label": "itm_6m_put", "spot": 100.0, "strike": 110.0, "maturity": 0.5, "is_call": False},
    ]


def _default_model(heston_qmc, rate: float):
    model = heston_qmc.HestonParams()
    model.kappa = 2.0
    model.theta = 0.04
    model.sigma = 0.5
    model.rho = -0.7
    model.v0 = 0.04
    model.rate = rate
    return model


def _make_option(heston_qmc, *, spot: float, strike: float, maturity: float, is_call: bool):
    option = heston_qmc.OptionParams()
    option.spot = spot
    option.strike = strike
    option.maturity = maturity
    option.is_call = is_call
    return option


def _make_sim_cfg(heston_qmc, *, num_paths: int, num_steps: int, num_batches: int, seed: int):
    cfg = heston_qmc.SimulationConfig()
    cfg.num_paths = num_paths
    cfg.num_steps = num_steps
    cfg.num_batches = num_batches
    cfg.seed = seed
    cfg.use_antithetic = True
    return cfg


def run_quantitative_validation(
    out_file: Path,
    summary_file: Path,
    path_ladder: list[int],
    reference_paths: int,
    num_steps: int,
    num_batches: int,
    seed: int,
    rate: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    heston_qmc = load_heston_module()
    model = _default_model(heston_qmc, rate)

    rows: list[dict[str, float | str]] = []
    for item in _option_grid():
        option = _make_option(
            heston_qmc,
            spot=float(item["spot"]),
            strike=float(item["strike"]),
            maturity=float(item["maturity"]),
            is_call=bool(item["is_call"]),
        )

        reference_cfg = _make_sim_cfg(
            heston_qmc,
            num_paths=reference_paths,
            num_steps=max(num_steps, 64),
            num_batches=max(num_batches, 8),
            seed=seed,
        )
        reference_price = float(heston_qmc.price_option_qmc(option, model, reference_cfg).price)
        cos_reference_price = float(heston_qmc.price_option_cos(option, model, 200))

        bs_sigma = math.sqrt(max(1e-12, model.theta))
        bs_baseline_price = float(
            black_scholes_price(
                spot=float(item["spot"]),
                strike=float(item["strike"]),
                maturity=float(item["maturity"]),
                rate=rate,
                sigma=bs_sigma,
                option_type="call" if bool(item["is_call"]) else "put",
            )
        )

        prev_abs_error: float | None = None
        for num_paths in path_ladder:
            cfg = _make_sim_cfg(
                heston_qmc,
                num_paths=num_paths,
                num_steps=num_steps,
                num_batches=num_batches,
                seed=seed,
            )
            result = heston_qmc.price_option_qmc(option, model, cfg)

            estimate = float(result.price)
            std_error = float(result.std_error)
            ci95_half_width = 1.96 * std_error
            abs_error_ref = abs(estimate - reference_price)
            abs_error_cos = abs(estimate - cos_reference_price)
            mc_vs_cos_agreement = abs(reference_price - cos_reference_price)

            rows.append(
                {
                    "option_label": str(item["label"]),
                    "num_paths": float(num_paths),
                    "num_steps": float(num_steps),
                    "num_batches": float(num_batches),
                    "estimate_price": estimate,
                    "std_error": std_error,
                    "ci95_lower": estimate - ci95_half_width,
                    "ci95_upper": estimate + ci95_half_width,
                    "ci95_half_width": ci95_half_width,
                    "reference_price": reference_price,
                    "cos_reference_price": cos_reference_price,
                    "abs_error_vs_reference": abs_error_ref,
                    "abs_error_vs_cos": abs_error_cos,
                    "mc_vs_cos_agreement": mc_vs_cos_agreement,
                    "error_within_ci95": float(abs_error_ref <= ci95_half_width),
                    "baseline_model": "black_scholes_theta_vol",
                    "baseline_price": bs_baseline_price,
                    "abs_diff_vs_baseline": abs(estimate - bs_baseline_price),
                    "convergence_delta": 0.0 if prev_abs_error is None else abs_error_ref - prev_abs_error,
                    "convergence_improved": 0.0 if prev_abs_error is None else float(abs_error_ref <= prev_abs_error),
                }
            )
            prev_abs_error = abs_error_ref

    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby("option_label", as_index=False)
        .agg(
            final_num_paths=("num_paths", "max"),
            final_abs_error=("abs_error_vs_reference", "last"),
            final_ci95_half_width=("ci95_half_width", "last"),
            final_error_within_ci95_rate=("error_within_ci95", "mean"),
            convergence_improvement_rate=("convergence_improved", "mean"),
            mean_abs_diff_vs_baseline=("abs_diff_vs_baseline", "mean"),
        )
    )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out_file, index=False)
    summary.to_csv(summary_file, index=False)
    return detail, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantitative validation benchmarks for Heston-QMC")
    parser.add_argument("--out-file", type=Path, default=Path("output") / "quantitative_validation.csv")
    parser.add_argument("--summary-file", type=Path, default=Path("output") / "quantitative_validation_summary.csv")
    parser.add_argument("--path-ladder", type=str, default="500,1000,2000,4000")
    parser.add_argument("--reference-paths", type=int, default=12000)
    parser.add_argument("--num-steps", type=int, default=48)
    parser.add_argument("--num-batches", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rate", type=float, default=0.02)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path_ladder = _parse_path_ladder(args.path_ladder)

    detail, summary = run_quantitative_validation(
        out_file=args.out_file,
        summary_file=args.summary_file,
        path_ladder=path_ladder,
        reference_paths=max(max(path_ladder), int(args.reference_paths)),
        num_steps=max(8, int(args.num_steps)),
        num_batches=max(2, int(args.num_batches)),
        seed=int(args.seed),
        rate=float(args.rate),
    )

    print(f"Saved quantitative validation detail: {args.out_file}")
    print(f"Saved quantitative validation summary: {args.summary_file}")
    print(summary.to_string(index=False))
    print(f"Rows: {len(detail)}")


if __name__ == "__main__":
    main()
