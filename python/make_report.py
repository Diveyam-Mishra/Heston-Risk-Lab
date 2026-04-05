from __future__ import annotations

import argparse
import importlib
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run_step(cmd: list[str], label: str, heartbeat_secs: int = 30) -> None:
    print(f"\n[{label}] {' '.join(cmd)}")
    start = time.perf_counter()
    proc = subprocess.Popen(cmd)
    last_heartbeat = start

    while True:
        code = proc.poll()
        now = time.perf_counter()

        if code is not None:
            if code != 0:
                raise SystemExit(f"Step failed: {label} (exit={code})")
            print(f"[{label}] completed in {now - start:.1f}s")
            return

        if now - last_heartbeat >= heartbeat_secs:
            print(f"[{label}] still running... elapsed={now - start:.1f}s")
            last_heartbeat = now

        time.sleep(1.0)


def resolve_cmake_executable() -> str:
    found = shutil.which("cmake")
    if found:
        return found

    try:
        cmake_pkg = importlib.import_module("cmake")
        cmake_bin_dir = Path(str(cmake_pkg.CMAKE_BIN_DIR))
        exe_name = "cmake.exe" if sys.platform.startswith("win") else "cmake"
        candidate = cmake_bin_dir / exe_name
        if candidate.exists():
            return str(candidate)
    except ModuleNotFoundError:
        pass

    raise SystemExit("CMake not found. Install CMake or `pip install cmake` in the active environment.")


def ensure_heston_module(root: Path, py: str) -> None:
    try:
        importlib.import_module("heston_qmc")
        return
    except ModuleNotFoundError:
        pass

    pybind_dir_result = subprocess.run(
        [py, "-c", "import pybind11; print(pybind11.get_cmake_dir())"], capture_output=True, text=True
    )
    if pybind_dir_result.returncode != 0:
        raise SystemExit("Unable to query pybind11 CMake directory")
    pybind_dir = pybind_dir_result.stdout.strip()

    cmake_exe = resolve_cmake_executable()
    run_step(
        [
            cmake_exe,
            "-S",
            str(root),
            "-B",
            str(root / "build"),
            "-DBUILD_PYTHON_BINDINGS=ON",
            f"-Dpybind11_DIR={pybind_dir}",
        ],
        "Configure CMake",
    )
    run_step([cmake_exe, "--build", str(root / "build"), "--config", "Release"], "Build C++/pybind module")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full quant report pipeline: data + calibration + stress")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory for regime data CSV files")
    parser.add_argument("--out-dir", type=Path, default=Path("output"), help="Directory for calibration/stress outputs")
    parser.add_argument("--ticker", type=str, default="SPY", help="Ticker used for calibration")
    parser.add_argument("--risk-free-rate", type=float, default=0.02, help="Constant risk-free rate")
    parser.add_argument("--scenarios", type=int, default=120, help="Stress scenario count")
    parser.add_argument("--horizon-days", type=int, default=10, help="Stress horizon in trading days")
    parser.add_argument("--num-paths", type=int, default=10000, help="QMC paths per pricing call")
    parser.add_argument("--num-steps", type=int, default=48, help="Simulation steps per path")
    parser.add_argument("--num-batches", type=int, default=6, help="Randomized QMC batches")
    parser.add_argument(
        "--bootstrap-method",
        type=str,
        choices=["iid", "moving_block", "circular_block", "stationary"],
        default="stationary",
        help="Bootstrap mode for stress simulation",
    )
    parser.add_argument(
        "--price-mode",
        type=str,
        choices=["adj_close", "close"],
        default="adj_close",
        help="Price field mode for data download",
    )
    parser.add_argument(
        "--skip-download-data",
        action="store_true",
        help="Skip download_data step and use existing CSVs in --data-dir",
    )
    parser.add_argument(
        "--quality-profile",
        type=str,
        choices=["fast", "balanced", "high", "extreme"],
        default="high",
        help="Preset quality/runtime profile",
    )
    parser.add_argument("--fast", action="store_true", help="Alias for --quality-profile fast")
    parser.add_argument("--include-benchmark", action="store_true", help="Also run runtime benchmark presets")
    parser.add_argument("--skip-calibration", action="store_true", help="Skip market calibration step")
    parser.add_argument(
        "--enable-portfolio-risk",
        action="store_true",
        help="Compute portfolio VaR/CVaR and aggregated book Greeks during PnL attribution",
    )
    parser.add_argument(
        "--positions-file",
        type=Path,
        default=None,
        help="Optional CSV with instrument,quantity,spot for portfolio risk aggregation",
    )
    parser.add_argument("--heartbeat-secs", type=int, default=30, help="Status heartbeat interval in seconds")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    py = sys.executable

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.data_dir.mkdir(parents=True, exist_ok=True)

    ensure_heston_module(root, py)

    profile = "fast" if args.fast else args.quality_profile

    if profile == "fast":
        args.scenarios = min(args.scenarios, 8)
        args.horizon_days = min(args.horizon_days, 5)
        args.num_paths = min(args.num_paths, 1500)
        args.num_steps = min(args.num_steps, 24)
        args.num_batches = min(args.num_batches, 3)
    elif profile == "balanced":
        args.scenarios = min(args.scenarios, 25)
        args.horizon_days = min(args.horizon_days, 7)
        args.num_paths = min(args.num_paths, 3500)
        args.num_steps = min(args.num_steps, 32)
        args.num_batches = min(args.num_batches, 4)
    elif profile == "high":
        args.scenarios = min(args.scenarios, 50)
        args.horizon_days = min(args.horizon_days, 10)
        args.num_paths = min(args.num_paths, 8000)
        args.num_steps = min(args.num_steps, 48)
        args.num_batches = min(args.num_batches, 5)
    else:
        args.scenarios = min(args.scenarios, 80)
        args.horizon_days = min(args.horizon_days, 10)
        args.num_paths = min(args.num_paths, 12000)
        args.num_steps = min(args.num_steps, 56)
        args.num_batches = min(args.num_batches, 6)

    if args.skip_download_data:
        print("[Download Data] skipped (--skip-download-data)")
    else:
        run_step(
            [
                py,
                str(root / "python" / "download_data.py"),
                "--data-dir",
                str(args.data_dir),
                "--price-mode",
                args.price_mode,
                "--quality-report",
                str(args.out_dir / "data_quality_report.csv"),
            ],
            "Download Data",
            heartbeat_secs=args.heartbeat_secs,
        )

    if not args.skip_calibration:
        if profile == "fast":
            calib_max_expiries, calib_max_strikes = 1, 4
            calib_num_paths, calib_num_steps, calib_num_batches = 1500, 24, 3
            calib_initial_samples, calib_refine_steps = 24, 20
            calib_max_runtime_seconds = 240
        elif profile == "balanced":
            calib_max_expiries, calib_max_strikes = 2, 5
            calib_num_paths, calib_num_steps, calib_num_batches = 4000, 32, 4
            calib_initial_samples, calib_refine_steps = 40, 30
            calib_max_runtime_seconds = 420
        elif profile == "high":
            calib_max_expiries, calib_max_strikes = 2, 6
            calib_num_paths, calib_num_steps, calib_num_batches = 8000, 48, 5
            calib_initial_samples, calib_refine_steps = 60, 40
            calib_max_runtime_seconds = 900
        else:
            calib_max_expiries, calib_max_strikes = 3, 8
            calib_num_paths, calib_num_steps, calib_num_batches = 15000, 64, 6
            calib_initial_samples, calib_refine_steps = 120, 80
            calib_max_runtime_seconds = 0

        run_step(
            [
                py,
                str(root / "python" / "calibrate_heston.py"),
                "--ticker",
                args.ticker,
                "--risk-free-rate",
                str(args.risk_free_rate),
                "--max-expiries",
                str(calib_max_expiries),
                "--max-strikes",
                str(calib_max_strikes),
                "--num-paths",
                str(calib_num_paths),
                "--num-steps",
                str(calib_num_steps),
                "--num-batches",
                str(calib_num_batches),
                "--initial-samples",
                str(calib_initial_samples),
                "--refine-steps",
                str(calib_refine_steps),
                "--max-runtime-seconds",
                str(calib_max_runtime_seconds),
                "--progress-every",
                "5",
                "--out-dir",
                str(args.out_dir),
            ],
            "Calibrate Heston",
            heartbeat_secs=args.heartbeat_secs,
        )

    stress_cmd = [
        py,
        str(root / "python" / "stress_test.py"),
        "--data-dir",
        str(args.data_dir),
        "--out-dir",
        str(args.out_dir),
        "--scenarios",
        str(args.scenarios),
        "--horizon-days",
        str(args.horizon_days),
        "--num-paths",
        str(args.num_paths),
        "--num-steps",
        str(args.num_steps),
        "--num-batches",
        str(args.num_batches),
        "--bootstrap-method",
        args.bootstrap_method,
        "--price-mode",
        args.price_mode,
    ]
    if not args.skip_download_data:
        stress_cmd.append("--auto-download-data")
    if args.bootstrap_method != "iid":
        stress_cmd.append("--auto-block-length")
    if profile == "fast":
        stress_cmd.append("--fast-mode")

    run_step(stress_cmd, "Stress Test", heartbeat_secs=args.heartbeat_secs)

    stat_scenarios = 30 if profile == "fast" else 80 if profile == "balanced" else 140 if profile == "high" else 200
    run_step(
        [
            py,
            str(root / "python" / "stat_validation.py"),
            "--data-dir",
            str(args.data_dir),
            "--out-file",
            str(args.out_dir / "statistical_validation.csv"),
            "--scenarios",
            str(stat_scenarios),
            "--horizon-days",
            str(args.horizon_days),
        ],
        "Statistical Validation",
        heartbeat_secs=args.heartbeat_secs,
    )

    if profile == "fast":
        quant_path_ladder = "400,800,1200"
        quant_reference_paths = 2500
    elif profile == "balanced":
        quant_path_ladder = "500,1000,2000,3000"
        quant_reference_paths = 4500
    elif profile == "high":
        quant_path_ladder = "750,1500,3000,6000"
        quant_reference_paths = 9000
    else:
        quant_path_ladder = "1000,2000,4000,8000"
        quant_reference_paths = 14000

    run_step(
        [
            py,
            str(root / "python" / "quant_validation.py"),
            "--out-file",
            str(args.out_dir / "quantitative_validation.csv"),
            "--summary-file",
            str(args.out_dir / "quantitative_validation_summary.csv"),
            "--path-ladder",
            quant_path_ladder,
            "--reference-paths",
            str(quant_reference_paths),
            "--num-steps",
            str(args.num_steps),
            "--num-batches",
            str(args.num_batches),
            "--seed",
            "42",
            "--rate",
            str(args.risk_free_rate),
        ],
        "Quantitative Validation",
        heartbeat_secs=args.heartbeat_secs,
    )

    surface_candidates = sorted(args.out_dir.glob("surface_*"))
    if surface_candidates:
        pnl_cmd = [
            py,
            str(root / "python" / "pnl_attribution.py"),
            "--surface-file",
            str(surface_candidates[0]),
            "--out-file",
            str(args.out_dir / "pnl_attribution.csv"),
        ]
        if args.enable_portfolio_risk:
            pnl_cmd.extend(
                [
                    "--portfolio-out-file",
                    str(args.out_dir / "portfolio_risk.csv"),
                    "--portfolio-summary-file",
                    str(args.out_dir / "portfolio_risk_summary.csv"),
                ]
            )
            if args.positions_file is not None:
                pnl_cmd.extend(["--positions-file", str(args.positions_file)])

        run_step(
            pnl_cmd,
            "PnL Attribution",
            heartbeat_secs=args.heartbeat_secs,
        )

    if args.include_benchmark:
        run_step(
            [
                py,
                str(root / "python" / "benchmark_suite.py"),
                "--data-dir",
                str(args.data_dir),
                "--out-dir",
                str(args.out_dir),
                "--out-file",
                str(args.out_dir / "benchmark_runtime.csv"),
            ],
            "Benchmark Suite",
            heartbeat_secs=args.heartbeat_secs,
        )

    run_step(
        [
            py,
            str(root / "python" / "risk_memo.py"),
            "--out-dir",
            str(args.out_dir),
            "--memo-file",
            str(args.out_dir / "risk_memo.md"),
        ],
        "Risk Memo",
        heartbeat_secs=args.heartbeat_secs,
    )

    print("\nPipeline complete.")
    print(f"- Data: {args.data_dir}")
    print(f"- Outputs: {args.out_dir}")
    print("- Open notebooks/risk_report.ipynb to explore charts")


if __name__ == "__main__":
    main()
