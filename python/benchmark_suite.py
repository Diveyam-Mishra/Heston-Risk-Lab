from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd


PRESETS = {
    "fast": {"scenarios": 10, "horizon_days": 5, "num_paths": 1000, "num_steps": 16, "num_batches": 2},
    "research": {"scenarios": 40, "horizon_days": 10, "num_paths": 4000, "num_steps": 32, "num_batches": 4},
    "prod": {"scenarios": 80, "horizon_days": 10, "num_paths": 8000, "num_steps": 48, "num_batches": 6},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark runtime presets for stress engine")
    parser.add_argument("--out-file", type=Path, default=Path("output") / "benchmark_runtime.csv")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    py = sys.executable

    rows = []
    for name, cfg in PRESETS.items():
        cmd = [
            py,
            str(root / "python" / "stress_test.py"),
            "--data-dir",
            str(args.data_dir),
            "--out-dir",
            str(args.out_dir),
            "--scenarios",
            str(cfg["scenarios"]),
            "--horizon-days",
            str(cfg["horizon_days"]),
            "--num-paths",
            str(cfg["num_paths"]),
            "--num-steps",
            str(cfg["num_steps"]),
            "--num-batches",
            str(cfg["num_batches"]),
            "--bootstrap-method",
            "stationary",
            "--auto-block-length",
            "--fast-mode",
        ]

        t0 = time.perf_counter()
        result = subprocess.run(cmd)
        elapsed = time.perf_counter() - t0

        rows.append(
            {
                "preset": name,
                "elapsed_seconds": elapsed,
                "exit_code": float(result.returncode),
                "scenarios": float(cfg["scenarios"]),
                "num_paths": float(cfg["num_paths"]),
                "num_steps": float(cfg["num_steps"]),
                "num_batches": float(cfg["num_batches"]),
            }
        )

    out = pd.DataFrame(rows)
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_file, index=False)
    print(f"Saved benchmark runtime report: {args.out_file}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
