from __future__ import annotations

import numpy as np
from typing import cast

from python.bootstrap import BootstrapMethod, bootstrap_cumulative_shocks


def test_bootstrap_methods_return_expected_shapes() -> None:
    returns = np.array([-0.02, 0.01, 0.015, -0.03, 0.02], dtype=float)

    for method in ["iid", "moving_block", "circular_block", "stationary"]:
        shocks, block = bootstrap_cumulative_shocks(
            returns=returns,
            horizon_days=5,
            scenarios=7,
            method=cast(BootstrapMethod, method),
            seed=42,
            block_size=3,
            auto_block_length=False,
        )
        assert shocks.shape == (7,)
        assert np.isfinite(shocks).all()
        if method == "iid":
            assert block is None
        else:
            assert block == 3
