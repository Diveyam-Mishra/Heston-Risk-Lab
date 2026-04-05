from __future__ import annotations

import importlib
from pathlib import Path


def load_heston_module():
    try:
        return importlib.import_module("heston_qmc")
    except ModuleNotFoundError:
        import sys

        root = Path(__file__).resolve().parents[1]
        candidates = [
            root / "build" / "Release",
            root / "build" / "Debug",
            root / "build",
        ]
        for path in candidates:
            if path.exists():
                sys.path.insert(0, str(path))
        return importlib.import_module("heston_qmc")


heston_qmc = load_heston_module()


def main() -> None:
    model = heston_qmc.HestonParams()
    model.kappa = 2.1
    model.theta = 0.04
    model.sigma = 0.55
    model.rho = -0.72
    model.v0 = 0.05
    model.rate = 0.015

    option = heston_qmc.OptionParams()
    option.spot = 100.0
    option.strike = 100.0
    option.maturity = 30 / 252
    option.is_call = True

    cfg = heston_qmc.SimulationConfig()
    cfg.num_paths = 60000
    cfg.num_steps = 64
    cfg.num_batches = 12
    cfg.seed = 42

    px = heston_qmc.price_option_qmc(option, model, cfg)
    gr = heston_qmc.finite_difference_greeks(option, model, cfg, 0.01, 0.05)

    print(f"Price: {px.price:.6f}  stderr={px.std_error:.6f}")
    print(f"Delta: {gr.delta:.6f}")
    print(f"Gamma: {gr.gamma:.6f}")
    print(f"Vega : {gr.vega:.6f}")


if __name__ == "__main__":
    main()
