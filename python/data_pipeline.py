from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DataContract:
    required_columns: tuple[str, ...] = ("date", "return")
    optional_columns: tuple[str, ...] = ("ticker", "source", "price_mode")


REGIME_WINDOWS: dict[str, tuple[str, str]] = {
    "gfc_2008": ("2008-01-01", "2009-01-01"),
    "covid_march_2020": ("2020-03-01", "2020-04-01"),
    "eu_debt_2011": ("2011-08-01", "2011-10-01"),
    "inflation_shock_2022": ("2022-01-01", "2022-11-01"),
}


def _extract_price_series(frame: pd.DataFrame, price_field: str) -> pd.Series:
    target_col = "Adj Close" if price_field == "adj_close" else "Close"

    if frame.empty:
        raise ValueError("No market data returned by yfinance")

    if isinstance(frame.columns, pd.MultiIndex):
        if target_col in frame.columns.get_level_values(0):
            prices = frame[target_col]
        else:
            raise ValueError(f"Expected '{target_col}' in yfinance output")
    elif target_col in frame.columns:
        prices = frame[target_col]
    else:
        raise ValueError(f"Expected '{target_col}' in yfinance output")

    if isinstance(prices, pd.DataFrame):
        if prices.shape[1] == 0:
            raise ValueError("No price column found after normalization")
        first_col = prices.columns[0]
        prices = prices[first_col]

    if not isinstance(prices, pd.Series):
        raise ValueError("Price normalization did not produce a pandas Series")

    return prices.astype(float)


def validate_return_frame(frame: pd.DataFrame, contract: DataContract | None = None) -> None:
    spec = contract or DataContract()
    missing = [col for col in spec.required_columns if col not in frame.columns]
    if missing:
        raise ValueError(f"Return frame missing required columns: {missing}")

    if frame["date"].isna().any() or frame["return"].isna().any():
        raise ValueError("Return frame contains nulls in required fields")

    parsed = pd.to_datetime(frame["date"], utc=True, errors="coerce")
    if parsed.isna().any():
        raise ValueError("Return frame contains non-UTC/invalid timestamps")

    if parsed.duplicated().any():
        raise ValueError("Return frame contains duplicate timestamps")

    if not np.isfinite(frame["return"].to_numpy(dtype=float)).all():
        raise ValueError("Return frame has non-finite return values")

    if len(frame) == 0:
        raise ValueError("Return frame must contain at least one row")


def _daily_returns_from_prices(prices: pd.Series, ticker: str, source: str, price_mode: str) -> pd.DataFrame:
    returns = prices.pct_change().dropna()
    timestamps = pd.to_datetime(returns.index, utc=True)

    out = pd.DataFrame(
        {
            "date": timestamps.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "return": returns.to_numpy(dtype=float),
            "ticker": ticker,
            "source": source,
            "price_mode": price_mode,
        }
    )
    validate_return_frame(out)
    return out


def download_sp500_returns(
    start: str,
    end: str,
    ticker: str = "^GSPC",
    price_field: Literal["adj_close", "close"] = "adj_close",
    auto_adjust: bool = False,
) -> pd.DataFrame:
    yf = importlib.import_module("yfinance")
    frame = yf.download(ticker, start=start, end=end, auto_adjust=auto_adjust, progress=False)
    prices = _extract_price_series(frame, price_field=price_field)
    return _daily_returns_from_prices(prices, ticker=ticker, source="yfinance", price_mode=price_field)


def _slice_regime_windows(full: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    timestamps = pd.to_datetime(full["date"], utc=True)
    gfc = full[(timestamps >= pd.Timestamp("2008-01-01", tz="UTC")) & (timestamps < pd.Timestamp("2009-01-01", tz="UTC"))].copy()
    covid = full[(timestamps >= pd.Timestamp("2020-03-01", tz="UTC")) & (timestamps < pd.Timestamp("2020-04-01", tz="UTC"))].copy()
    return gfc, covid


def slice_named_regimes(full: pd.DataFrame, windows: dict[str, tuple[str, str]] | None = None) -> dict[str, pd.DataFrame]:
    timestamps = pd.to_datetime(full["date"], utc=True)
    ranges = windows or REGIME_WINDOWS
    out: dict[str, pd.DataFrame] = {}

    for name, (start, end) in ranges.items():
        segment = full[
            (timestamps >= pd.Timestamp(start, tz="UTC")) & (timestamps < pd.Timestamp(end, tz="UTC"))
        ].copy()
        if not segment.empty:
            out[name] = segment

    return out


def ensure_regime_return_files(
    data_dir: Path,
    ticker: str = "^GSPC",
    price_mode: Literal["adj_close", "close"] = "adj_close",
    also_write_raw_prices: bool = True,
) -> dict[str, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)

    suffix = "adj" if price_mode == "adj_close" else "raw"
    full_path = data_dir / f"sp500_full_returns_2007_2020_{suffix}.csv"
    gfc_path = data_dir / "sp500_2008_returns.csv"
    covid_path = data_dir / "sp500_2020_march_returns.csv"
    raw_prices_path = data_dir / "sp500_full_prices_raw_2007_2020.csv"

    full = download_sp500_returns(
        start="2007-01-01",
        end="2020-04-01",
        ticker=ticker,
        price_field=price_mode,
        auto_adjust=False,
    )
    validate_return_frame(full)
    full.to_csv(full_path, index=False)

    gfc, covid = _slice_regime_windows(full)
    if gfc.empty or covid.empty:
        raise ValueError("Downloaded dataset did not contain expected regime windows")

    validate_return_frame(gfc)
    validate_return_frame(covid)

    gfc.to_csv(gfc_path, index=False)
    covid.to_csv(covid_path, index=False)

    if also_write_raw_prices:
        yf = importlib.import_module("yfinance")
        raw_frame = yf.download(ticker, start="2007-01-01", end="2020-04-01", auto_adjust=False, progress=False)
        raw_frame.to_csv(raw_prices_path)

    return {
        "full": full_path,
        "gfc_2008": gfc_path,
        "covid_march_2020": covid_path,
        "raw_prices": raw_prices_path,
    }


def ensure_all_regime_return_files(
    data_dir: Path,
    ticker: str = "^GSPC",
    price_mode: Literal["adj_close", "close"] = "adj_close",
    also_write_raw_prices: bool = True,
    full_start: str = "2007-01-01",
    full_end: str = "2023-01-01",
) -> dict[str, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)

    suffix = "adj" if price_mode == "adj_close" else "raw"
    full_path = data_dir / f"sp500_full_returns_{full_start}_{full_end}_{suffix}.csv".replace("-", "")
    raw_prices_path = data_dir / f"sp500_full_prices_raw_{full_start}_{full_end}.csv".replace("-", "")

    full = download_sp500_returns(
        start=full_start,
        end=full_end,
        ticker=ticker,
        price_field=price_mode,
        auto_adjust=False,
    )
    validate_return_frame(full)
    full.to_csv(full_path, index=False)

    regimes = slice_named_regimes(full)
    if not regimes:
        raise ValueError("No regime windows extracted from downloaded data")

    output_paths: dict[str, Path] = {"full": full_path}
    for regime_name, regime_df in regimes.items():
        validate_return_frame(regime_df)
        out_path = data_dir / f"sp500_{regime_name}_returns.csv"
        regime_df.to_csv(out_path, index=False)
        output_paths[regime_name] = out_path

    if also_write_raw_prices:
        yf = importlib.import_module("yfinance")
        raw_frame = yf.download(ticker, start=full_start, end=full_end, auto_adjust=False, progress=False)
        raw_frame.to_csv(raw_prices_path)
        output_paths["raw_prices"] = raw_prices_path

    return output_paths


def summary_stats(csv_path: Path) -> dict[str, float]:
    frame = pd.read_csv(csv_path)
    returns = frame["return"].to_numpy(dtype=float)
    return {
        "obs": float(len(returns)),
        "mean": float(np.mean(returns)),
        "std": float(np.std(returns)),
        "min": float(np.min(returns)),
        "max": float(np.max(returns)),
    }
