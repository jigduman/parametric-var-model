"""Core calculations and market-data adapters for the V1 parametric VaR model."""

from __future__ import annotations

from datetime import datetime, timezone
from numbers import Integral, Real
from pathlib import Path
from typing import Mapping, Sequence
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm


MODEL_VERSION = "1.0.0"
SUPPORTED_CURRENCIES = {"CAD", "USD"}
V1_ESTIMATION_WINDOW = 252
V1_HORIZONS = (1, 10)
V1_CONFIDENCE_LEVELS = (0.95, 0.99)
WEIGHT_TOLERANCE = 1e-6


def normalize_ticker_weights(ticker_weights: Mapping[str, Real]) -> dict[str, float]:
    """Return uppercase tickers and float weights without silently normalizing weights."""
    if not isinstance(ticker_weights, Mapping) or not ticker_weights:
        raise ValueError("At least one ticker and weight must be supplied.")

    normalized: dict[str, float] = {}
    for raw_ticker, raw_weight in ticker_weights.items():
        if not isinstance(raw_ticker, str) or not raw_ticker.strip():
            raise ValueError("Every ticker must be a non-empty string.")
        ticker = raw_ticker.strip().upper()
        if ticker in normalized:
            raise ValueError(f"Ticker {ticker!r} appears more than once after normalization.")
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, Real):
            raise ValueError(f"Weight for {ticker} must be numeric.")
        weight = float(raw_weight)
        if not np.isfinite(weight):
            raise ValueError(f"Weight for {ticker} must be finite.")
        if not 0.0 <= weight <= 1.0:
            raise ValueError(f"Weight for {ticker} must be between 0 and 1 for V1.")
        normalized[ticker] = weight

    weight_sum = float(sum(normalized.values()))
    if not np.isclose(weight_sum, 1.0, atol=WEIGHT_TOLERANCE, rtol=0.0):
        raise ValueError(
            f"Portfolio weights must sum to 1.000000 within {WEIGHT_TOLERANCE:g}; "
            f"received {weight_sum:.8f}. Weights were not normalized."
        )
    return normalized


def validate_portfolio_inputs(
    ticker_weights: Mapping[str, Real],
    portfolio_value: Real,
    base_currency: str,
) -> None:
    """Raise a clear ValueError when a portfolio input violates V1 rules."""
    normalize_ticker_weights(ticker_weights)
    if isinstance(portfolio_value, bool) or not isinstance(portfolio_value, Real):
        raise ValueError("Portfolio value must be numeric.")
    if not np.isfinite(float(portfolio_value)) or float(portfolio_value) <= 0:
        raise ValueError("Portfolio value must be finite and strictly positive.")
    if base_currency not in SUPPORTED_CURRENCIES:
        raise ValueError("Base currency must be exactly 'CAD' or 'USD'.")


def validate_model_settings(
    portfolio_name: str,
    estimation_window: int,
    backtest_days: int,
    horizons: Sequence[int],
    confidence_levels: Sequence[float],
) -> None:
    """Validate the fixed V1 model settings exposed in the notebook."""
    if not isinstance(portfolio_name, str) or not portfolio_name.strip():
        raise ValueError("Portfolio name must be a non-empty string.")
    if estimation_window != V1_ESTIMATION_WINDOW:
        raise ValueError("V1 requires ESTIMATION_WINDOW = 252.")
    if isinstance(backtest_days, bool) or not isinstance(backtest_days, Integral) or backtest_days <= 0:
        raise ValueError("BACKTEST_DAYS must be a positive integer.")
    if tuple(horizons) != V1_HORIZONS:
        raise ValueError("V1 requires HORIZONS = (1, 10).")
    if tuple(confidence_levels) != V1_CONFIDENCE_LEVELS:
        raise ValueError("V1 requires CONFIDENCE_LEVELS = (0.95, 0.99).")


def validate_ticker_currencies(
    tickers: list[str],
    base_currency: str,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return detected currencies or raise for mismatches and unresolved metadata."""
    if base_currency not in SUPPORTED_CURRENCIES:
        raise ValueError("Base currency must be exactly 'CAD' or 'USD'.")
    normalized_tickers = _normalize_ticker_list(tickers)
    normalized_overrides = {
        str(ticker).strip().upper(): str(currency).strip().upper()
        for ticker, currency in (overrides or {}).items()
    }
    unknown_override_tickers = sorted(set(normalized_overrides) - set(normalized_tickers))
    if unknown_override_tickers:
        raise ValueError(f"Currency overrides contain unknown tickers: {unknown_override_tickers}.")

    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("yfinance is required for ticker currency validation.") from exc

    detected: dict[str, str] = {}
    unresolved: list[str] = []
    for ticker in normalized_tickers:
        if ticker in normalized_overrides:
            currency = normalized_overrides[ticker]
        else:
            currency = ""
            instrument = yf.Ticker(ticker)
            try:
                fast_info = instrument.fast_info
                currency = str(fast_info.get("currency") or "").upper()
            except Exception:
                currency = ""
            if not currency:
                try:
                    currency = str(instrument.info.get("currency") or "").upper()
                except Exception:
                    currency = ""
        if not currency:
            unresolved.append(ticker)
        else:
            detected[ticker] = currency

    if unresolved:
        suggestions = ", ".join(f'"{ticker}": "{base_currency}"' for ticker in unresolved)
        raise ValueError(
            "Trading currency could not be resolved for: "
            f"{', '.join(unresolved)}. Verify it and add an explicit override, e.g. {{{suggestions}}}."
        )

    mismatches = {
        ticker: currency for ticker, currency in detected.items() if currency != base_currency
    }
    if mismatches:
        details = "; ".join(
            f"{ticker}: detected {currency}, required {base_currency}"
            for ticker, currency in mismatches.items()
        )
        raise ValueError(f"Trading-currency mismatch — {details}.")
    return detected


def download_adjusted_prices(
    tickers: list[str],
    period: str = "3y",
    cache_path: str | Path | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Download split/dividend-adjusted daily closes, optionally using a CSV cache."""
    normalized_tickers = _normalize_ticker_list(tickers)
    cache = Path(cache_path) if cache_path is not None else None
    if cache is not None and cache.exists() and not refresh:
        cached = pd.read_csv(cache, index_col=0, parse_dates=True)
        cached.columns = [str(column).upper() for column in cached.columns]
        return _validate_downloaded_prices(cached, normalized_tickers)

    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("yfinance is required to download market data.") from exc

    try:
        raw = yf.download(
            tickers=normalized_tickers,
            period=period,
            interval="1d",
            auto_adjust=True,
            actions=False,
            group_by="column",
            threads=True,
            progress=False,
            multi_level_index=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Adjusted-price download failed for {normalized_tickers}. Retry later or use a valid cache."
        ) from exc
    if raw is None or raw.empty:
        raise RuntimeError(f"Adjusted-price download returned no data for {normalized_tickers}.")

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            prices = raw["Close"]
        elif "Close" in raw.columns.get_level_values(1):
            prices = raw.xs("Close", axis=1, level=1)
        else:
            raise ValueError("Downloaded data does not contain an adjusted Close field.")
    elif "Close" in raw.columns and len(normalized_tickers) == 1:
        prices = raw[["Close"]].rename(columns={"Close": normalized_tickers[0]})
    else:
        raise ValueError("Downloaded data does not contain the expected Close columns.")

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=normalized_tickers[0])
    prices.columns = [str(column).upper() for column in prices.columns]
    prices = _validate_downloaded_prices(prices, normalized_tickers)
    prices.attrs["retrieved_at_utc"] = datetime.now(timezone.utc).isoformat()
    prices.attrs["provider"] = "yfinance"
    prices.attrs["auto_adjust"] = True

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(cache)
    return prices


def build_simple_returns(
    prices: pd.DataFrame,
    min_aligned_prices: int = 503,
) -> pd.DataFrame:
    """Align valid prices by date intersection and construct finite simple returns."""
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("Price data must be a non-empty DataFrame.")
    if prices.columns.duplicated().any():
        raise ValueError("Price data contains duplicate ticker columns.")
    if prices.index.duplicated().any():
        raise ValueError("Price data contains duplicate dates.")
    if isinstance(min_aligned_prices, bool) or not isinstance(min_aligned_prices, Integral):
        raise ValueError("min_aligned_prices must be an integer.")
    if min_aligned_prices < 2:
        raise ValueError("At least two aligned prices are required.")

    clean = prices.copy().sort_index()
    try:
        clean = clean.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("All price values must be numeric.") from exc
    clean = clean.replace([np.inf, -np.inf], np.nan)
    original_rows = len(clean)
    clean = clean.dropna(axis=0, how="any")
    removed_rows = original_rows - len(clean)
    if removed_rows > max(10, int(0.05 * original_rows)):
        warnings.warn(
            f"Common-date alignment removed {removed_rows} of {original_rows} price rows.",
            RuntimeWarning,
            stacklevel=2,
        )
    if len(clean) < min_aligned_prices:
        raise ValueError(
            f"Insufficient aligned history: {len(clean)} prices available; "
            f"at least {min_aligned_prices} required."
        )
    if not np.isfinite(clean.to_numpy()).all():
        raise ValueError("Aligned prices contain non-finite values.")
    if (clean <= 0).to_numpy().any():
        raise ValueError("Aligned prices must all be strictly positive.")

    returns = clean.pct_change(fill_method=None).iloc[1:]
    if returns.isna().to_numpy().any() or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Cleaned returns contain missing or non-finite values.")
    returns = returns.loc[:, list(prices.columns)]
    returns.attrs.update(prices.attrs)
    returns.attrs["aligned_price_start"] = str(clean.index[0])
    returns.attrs["aligned_price_end"] = str(clean.index[-1])
    returns.attrs["aligned_price_count"] = len(clean)
    return returns


def calculate_parametric_var(
    returns_window: pd.DataFrame,
    weights: np.ndarray,
    portfolio_value: float,
    confidence_levels: tuple[float, ...] = V1_CONFIDENCE_LEVELS,
    horizons: tuple[int, ...] = V1_HORIZONS,
) -> pd.DataFrame:
    """Return current total VaR in decimal-return and monetary units."""
    weight_array = _validate_returns_and_weights(returns_window, weights)
    if not np.isfinite(portfolio_value) or portfolio_value <= 0:
        raise ValueError("Portfolio value must be finite and strictly positive.")
    if not confidence_levels or any(not 0 < level < 1 for level in confidence_levels):
        raise ValueError("Confidence levels must be strictly between 0 and 1.")
    if not horizons or any(isinstance(h, bool) or not isinstance(h, Integral) or h <= 0 for h in horizons):
        raise ValueError("Horizons must be positive integers.")

    covariance = _validated_covariance(returns_window)
    volatility = _portfolio_volatility(covariance.to_numpy(), weight_array)
    records: list[dict[str, float | int]] = []
    for horizon in horizons:
        for confidence in confidence_levels:
            percentage_var = float(norm.ppf(confidence) * volatility * np.sqrt(horizon))
            records.append(
                {
                    "Horizon Days": int(horizon),
                    "Confidence Level": float(confidence),
                    "Percentage VaR": percentage_var,
                    "Monetary VaR": float(portfolio_value * percentage_var),
                }
            )
    result = pd.DataFrame.from_records(records)
    result.attrs["daily_portfolio_volatility"] = volatility
    result.attrs["estimation_start"] = returns_window.index[0]
    result.attrs["estimation_end"] = returns_window.index[-1]
    result.attrs["return_count"] = len(returns_window)
    return result


def rolling_var_backtest(
    returns: pd.DataFrame,
    weights: np.ndarray,
    estimation_window: int = V1_ESTIMATION_WINDOW,
    backtest_days: int = 250,
    confidence_levels: tuple[float, ...] = V1_CONFIDENCE_LEVELS,
) -> pd.DataFrame:
    """Create one-day rolling VaR forecasts without using forecast-date returns."""
    weight_array = _validate_returns_and_weights(returns, weights)
    if isinstance(estimation_window, bool) or not isinstance(estimation_window, Integral) or estimation_window < 2:
        raise ValueError("estimation_window must be an integer of at least 2.")
    if isinstance(backtest_days, bool) or not isinstance(backtest_days, Integral) or backtest_days <= 0:
        raise ValueError("backtest_days must be a positive integer.")
    if len(returns) < estimation_window + backtest_days:
        raise ValueError(
            f"Backtest requires at least {estimation_window + backtest_days} returns; "
            f"received {len(returns)}."
        )
    if not confidence_levels or any(not 0 < level < 1 for level in confidence_levels):
        raise ValueError("Confidence levels must be strictly between 0 and 1.")

    first_test_position = len(returns) - backtest_days
    records: list[dict[str, object]] = []
    for test_position in range(first_test_position, len(returns)):
        estimation = returns.iloc[test_position - estimation_window : test_position]
        covariance = _validated_covariance(estimation)
        volatility = _portfolio_volatility(covariance.to_numpy(), weight_array)
        realized_return = float(returns.iloc[test_position].to_numpy(dtype=float) @ weight_array)
        record: dict[str, object] = {
            "Date": returns.index[test_position],
            "Realized Return": realized_return,
            "Estimation Start": estimation.index[0],
            "Estimation End": estimation.index[-1],
            "Estimation Count": len(estimation),
        }
        for confidence in confidence_levels:
            suffix = _confidence_suffix(confidence)
            percentage_var = float(norm.ppf(confidence) * volatility)
            record[f"VaR {suffix}"] = percentage_var
            record[f"Exception {suffix}"] = realized_return < -percentage_var
        records.append(record)
    return pd.DataFrame.from_records(records).set_index("Date")


def summarize_backtest(
    backtest: pd.DataFrame,
    confidence_levels: tuple[float, ...] = V1_CONFIDENCE_LEVELS,
) -> pd.DataFrame:
    """Summarize observed and expected one-day VaR exceptions."""
    if not isinstance(backtest, pd.DataFrame) or backtest.empty:
        raise ValueError("Backtest results must be a non-empty DataFrame.")
    records: list[dict[str, float | int]] = []
    observations = len(backtest)
    for confidence in confidence_levels:
        suffix = _confidence_suffix(confidence)
        column = f"Exception {suffix}"
        if column not in backtest:
            raise ValueError(f"Backtest results are missing {column!r}.")
        exceptions = int(backtest[column].astype(bool).sum())
        records.append(
            {
                "Confidence Level": float(confidence),
                "Observations": observations,
                "Exception Count": exceptions,
                "Observed Exception Rate": exceptions / observations,
                "Expected Exception Rate": 1.0 - confidence,
                "Expected Exception Count": observations * (1.0 - confidence),
            }
        )
    return pd.DataFrame.from_records(records)


def current_correlation(returns: pd.DataFrame, estimation_window: int = 252) -> pd.DataFrame:
    """Return the correlation matrix used for current-window diagnostics."""
    if len(returns) < estimation_window:
        raise ValueError(f"At least {estimation_window} returns are required.")
    window = returns.iloc[-estimation_window:]
    _validated_covariance(window)
    correlation = window.corr()
    if not np.isfinite(correlation.to_numpy()).all():
        raise ValueError("Correlation matrix contains non-finite values.")
    return correlation


def _normalize_ticker_list(tickers: Sequence[str]) -> list[str]:
    if not tickers:
        raise ValueError("At least one ticker must be supplied.")
    normalized: list[str] = []
    for ticker in tickers:
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("Every ticker must be a non-empty string.")
        cleaned = ticker.strip().upper()
        if cleaned in normalized:
            raise ValueError(f"Ticker {cleaned!r} appears more than once.")
        normalized.append(cleaned)
    return normalized


def _validate_downloaded_prices(prices: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("Downloaded price data is empty.")
    prices = prices.copy()
    prices.columns = [str(column).upper() for column in prices.columns]
    missing = [ticker for ticker in tickers if ticker not in prices.columns]
    if missing:
        raise ValueError(f"Downloaded response is missing requested tickers: {missing}.")
    prices = prices.loc[:, tickers].sort_index()
    if prices.index.duplicated().any():
        raise ValueError("Downloaded price data contains duplicate dates.")
    prices = prices.replace([np.inf, -np.inf], np.nan).dropna(axis=0, how="any")
    if prices.empty:
        raise ValueError("No common valid adjusted-price dates remain after alignment.")
    try:
        prices = prices.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Downloaded prices must be numeric.") from exc
    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError("Downloaded prices contain non-finite values after alignment.")
    if (prices <= 0).to_numpy().any():
        raise ValueError("Downloaded prices must be strictly positive.")
    return prices


def _validate_returns_and_weights(returns: pd.DataFrame, weights: np.ndarray) -> np.ndarray:
    if not isinstance(returns, pd.DataFrame) or returns.empty:
        raise ValueError("Returns must be a non-empty DataFrame.")
    if returns.columns.duplicated().any():
        raise ValueError("Return columns must be unique.")
    if returns.isna().to_numpy().any() or not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("Returns contain missing or non-finite values.")
    weight_array = np.asarray(weights, dtype=float)
    if weight_array.ndim != 1 or len(weight_array) != returns.shape[1]:
        raise ValueError("Weight vector length and return-column count must match.")
    if not np.isfinite(weight_array).all():
        raise ValueError("Weights must be finite.")
    return weight_array


def _validated_covariance(returns_window: pd.DataFrame) -> pd.DataFrame:
    covariance = returns_window.cov(ddof=1)
    expected = list(returns_window.columns)
    if list(covariance.index) != expected or list(covariance.columns) != expected:
        raise ValueError("Covariance labels do not match the return-column order.")
    values = covariance.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Covariance matrix contains non-finite values.")
    if np.any(np.diag(values) <= 0):
        zero_variance = [
            ticker for ticker, variance in zip(expected, np.diag(values)) if variance <= 0
        ]
        raise ValueError(f"Every holding must have positive sample variance: {zero_variance}.")
    if not np.allclose(values, values.T, atol=1e-12, rtol=1e-10):
        raise ValueError("Covariance matrix is not symmetric within tolerance.")
    condition_number = np.linalg.cond(values)
    if not np.isfinite(condition_number) or condition_number > 1e12:
        warnings.warn("Covariance matrix is singular or nearly singular.", RuntimeWarning, stacklevel=2)
    return covariance


def _portfolio_volatility(covariance: np.ndarray, weights: np.ndarray) -> float:
    variance = float(weights @ covariance @ weights)
    scale = max(1.0, float(np.max(np.abs(covariance))))
    tolerance = 1e-12 * scale
    if not np.isfinite(variance):
        raise ValueError("Portfolio variance is not finite.")
    if variance < -tolerance:
        raise ValueError(f"Portfolio variance is materially negative ({variance:.6g}).")
    if variance < 0:
        variance = 0.0
    return float(np.sqrt(variance))


def _confidence_suffix(confidence: float) -> str:
    return f"{confidence:.0%}"
