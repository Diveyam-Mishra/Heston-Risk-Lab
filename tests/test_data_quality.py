from __future__ import annotations

from pathlib import Path

import pandas as pd

from python.data_quality import quality_report_for_csv


def test_quality_report_basic(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample_returns.csv"
    pd.DataFrame(
        {
            "date": ["2020-03-10T00:00:00Z", "2020-03-11T00:00:00Z", "2020-03-12T00:00:00Z"],
            "return": [0.01, -0.02, 0.03],
        }
    ).to_csv(csv_path, index=False)

    report = quality_report_for_csv(csv_path)
    assert report["observations"] == 3.0
    assert report["missing_returns"] == 0.0
    assert report["duplicate_dates"] == 0.0
