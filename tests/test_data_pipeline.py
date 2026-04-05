from __future__ import annotations

import pandas as pd

from python.data_pipeline import _extract_price_series, slice_named_regimes


def test_extract_price_series_from_multiindex() -> None:
    idx = pd.to_datetime(["2020-01-01", "2020-01-02"]) 
    frame = pd.DataFrame(
        {
            ("Adj Close", "^GSPC"): [100.0, 101.0],
            ("Close", "^GSPC"): [99.5, 100.5],
        },
        index=idx,
    )

    series = _extract_price_series(frame, price_field="adj_close")
    assert list(series.astype(float)) == [100.0, 101.0]


def test_slice_named_regimes_respects_windows() -> None:
    frame = pd.DataFrame(
        {
            "date": [
                "2008-06-01T00:00:00Z",
                "2020-03-15T00:00:00Z",
                "2022-05-15T00:00:00Z",
            ],
            "return": [0.01, -0.03, -0.01],
        }
    )

    out = slice_named_regimes(frame)
    assert "gfc_2008" in out
    assert "covid_march_2020" in out
    assert "inflation_shock_2022" in out
