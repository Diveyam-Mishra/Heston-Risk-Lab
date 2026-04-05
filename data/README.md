Historical return files can be created automatically via `yfinance`:

```powershell
python python/download_data.py --data-dir data
```

Expected generated files:

- `sp500_full_returns_20070101_20230101_adj.csv` (or `_raw.csv` when `--price-mode close`)
- `sp500_gfc_2008_returns.csv`
- `sp500_covid_march_2020_returns.csv`
- `sp500_eu_debt_2011_returns.csv`
- `sp500_inflation_shock_2022_returns.csv`
- `sp500_full_prices_raw_20070101_20230101.csv` (immutable raw mirror unless `--skip-raw-mirror`)

Quality diagnostics are written to `output/data_quality_report.csv` by default.

If you provide custom files manually, include one return column named one of:

- `return`
- `returns`
- `ret`
- `daily_return`

Return values must be decimal daily returns (e.g., `-0.034` for -3.4%).
