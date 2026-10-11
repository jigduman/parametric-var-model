# Parametric Value-at-Risk Model

This project implements a variance-covariance VaR model for one long-only stock or ETF portfolio per notebook run. It reports 95% and 99% VaR over 1-day and 10-day horizons and performs a 250-day rolling one-day backtest.

[Author profile](https://github.com/jigduman) · [All projects](https://github.com/jigduman/jigduman/blob/main/PROJECTS.md)

## Repository guide

| File | Purpose |
| --- | --- |
| `parametric_var_model.ipynb` | Portfolio inputs, model execution, charts, and reporting |
| `var_model.py` | Reusable validation, data, risk, and backtest functions |
| `test_var_model.py` | Deterministic calculation and validation tests |
| `requirements.txt` | Python dependencies |

## Run the model

1. Create a Python 3.11+ environment.
2. Install dependencies with `python -m pip install -r requirements.txt`.
3. Start Jupyter Lab with `jupyter lab`.
4. Open `parametric_var_model.ipynb`.
5. Edit only the clearly labelled portfolio input cell, then run all cells.

The notebook downloads dividend- and split-adjusted closes from `yfinance`. Set `REFRESH_DATA = True` to replace the local price cache; leave it `False` to reuse a successful prior download.

## Validate the calculation engine

Run:

```bash
python -m unittest discover -s . -p 'test_*.py' -v
```

The tests are deterministic and do not require market-data access.

## Important interpretation

VaR is a model-based loss threshold, not a maximum possible loss. Version 1 assumes normally distributed returns, a zero mean, a stable equal-weighted covariance matrix, constant target weights through daily rebalancing, and square-root-of-time scaling. It excludes FX conversion, short positions, leverage, liquidity costs, derivatives, expected shortfall, and formal coverage tests.
