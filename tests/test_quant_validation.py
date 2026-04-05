from __future__ import annotations

from python.quant_validation import _parse_path_ladder


def test_parse_path_ladder_sorted_unique_and_minimum() -> None:
    ladder = _parse_path_ladder("1000, 500, 500, 20")
    assert ladder == [50, 500, 1000]
