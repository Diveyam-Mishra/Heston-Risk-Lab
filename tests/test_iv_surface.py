from __future__ import annotations

import numpy as np

from python.iv_surface import SVIParams, _svi_total_variance, fit_svi_slice


def test_svi_total_variance_is_finite() -> None:
    k = np.array([-0.2, -0.1, 0.0, 0.1, 0.2], dtype=float)
    p = SVIParams(a=0.02, b=0.2, rho=-0.3, m=0.0, sigma=0.25)
    w = _svi_total_variance(k, p)
    assert np.isfinite(w).all()
    assert (w > 0.0).all()


def test_fit_svi_slice_recovers_smooth_shape() -> None:
    maturity = 0.5
    fwd = 100.0
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0], dtype=float)

    true_p = SVIParams(a=0.015, b=0.22, rho=-0.35, m=0.0, sigma=0.18)
    k = np.log(strikes / fwd)
    total_var = _svi_total_variance(k, true_p)
    ivs = np.sqrt(np.maximum(1e-12, total_var / maturity))

    fitted = fit_svi_slice(strikes, ivs, maturity=maturity, fwd=fwd)
    fitted_tv = _svi_total_variance(k, fitted)

    assert np.max(np.abs(fitted_tv - total_var)) < 2e-3
