from __future__ import annotations

import pandas as pd
import pytest

from python.data_pipeline import validate_return_frame


def test_validate_return_frame_accepts_valid_data() -> None:
    frame = pd.DataFrame(
        {
            "date": ["2020-03-10T00:00:00Z", "2020-03-11T00:00:00Z"],
            "return": [0.01, -0.02],
        }
    )
    validate_return_frame(frame)


def test_validate_return_frame_rejects_duplicate_timestamps() -> None:
    frame = pd.DataFrame(
        {
            "date": ["2020-03-10T00:00:00Z", "2020-03-10T00:00:00Z"],
            "return": [0.01, -0.02],
        }
    )
    with pytest.raises(ValueError, match="duplicate"):
        validate_return_frame(frame)


def test_validate_return_frame_rejects_nonfinite_returns() -> None:
    frame = pd.DataFrame(
        {
            "date": ["2020-03-10T00:00:00Z", "2020-03-11T00:00:00Z"],
            "return": [0.01, float("nan")],
        }
    )
    with pytest.raises(ValueError, match="nulls"):
        validate_return_frame(frame)
