import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from var_model import (
    build_simple_returns,
    calculate_parametric_var,
    download_adjusted_prices,
    normalize_ticker_weights,
    rolling_var_backtest,
    summarize_backtest,
    validate_portfolio_inputs,
    validate_ticker_currencies,
)


class InputValidationTests(unittest.TestCase):
    def test_valid_inputs_and_normalization(self):
        validate_portfolio_inputs({" spy ": 0.6, "BND": 0.4}, 100_000, "USD")
        self.assertEqual(normalize_ticker_weights({" spy ": 1.0}), {"SPY": 1.0})

    def test_negative_and_bad_sum_weights_rejected(self):
        for weights in ({"A": 1.1, "B": -0.1}, {"A": 0.99}, {"A": 1.01}):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                validate_portfolio_inputs(weights, 100, "USD")

    def test_nonpositive_value_rejected(self):
        for value in (0, -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_portfolio_inputs({"A": 1.0}, value, "USD")

class CurrencyValidationTests(unittest.TestCase):
    def _fake_yfinance(self, currencies):
        fake = MagicMock()
        fake.Ticker.side_effect = lambda ticker: SimpleNamespace(
            fast_info={"currency": currencies.get(ticker)},
            info={"currency": currencies.get(ticker)},
        )
        return fake

    def test_currency_mismatch_rejected(self):
        fake = self._fake_yfinance({"SHOP.TO": "CAD"})
        with patch.dict("sys.modules", {"yfinance": fake}):
            with self.assertRaisesRegex(ValueError, "detected CAD, required USD"):
                validate_ticker_currencies(["SHOP.TO"], "USD")

    def test_unresolved_currency_requires_override(self):
        fake = self._fake_yfinance({"SPY": None})
        with patch.dict("sys.modules", {"yfinance": fake}):
            with self.assertRaisesRegex(ValueError, "explicit override"):
                validate_ticker_currencies(["SPY"], "USD")
            self.assertEqual(
                validate_ticker_currencies(["SPY"], "USD", {"SPY": "USD"}),
                {"SPY": "USD"},
            )


class DataConstructionTests(unittest.TestCase):
    def test_download_requests_adjusted_close_explicitly(self):
        dates = pd.date_range("2024-01-01", periods=4, freq="B")
        columns = pd.MultiIndex.from_product([["Close"], ["A", "B"]])
        raw = pd.DataFrame([[10, 20], [11, 21], [12, 22], [13, 23]], index=dates, columns=columns)
        fake = MagicMock()
        fake.download.return_value = raw
        with patch.dict("sys.modules", {"yfinance": fake}):
            prices = download_adjusted_prices(["A", "B"])
        self.assertEqual(list(prices.columns), ["A", "B"])
        kwargs = fake.download.call_args.kwargs
        self.assertTrue(kwargs["auto_adjust"])
        self.assertEqual(kwargs["interval"], "1d")
        self.assertFalse(kwargs["actions"])

    def test_common_date_intersection_and_simple_returns(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        prices = pd.DataFrame(
            {"A": [100, 101, np.nan, 103, 104], "B": [50, 51, 52, 53, 54]},
            index=dates[::-1],
        )
        returns = build_simple_returns(prices, min_aligned_prices=4)
        self.assertEqual(list(returns.columns), ["A", "B"])
        self.assertEqual(len(returns), 3)
        self.assertFalse(returns.isna().to_numpy().any())

    def test_one_fewer_return_than_price(self):
        prices = pd.DataFrame(
            {"A": np.linspace(100, 200, 10), "B": np.linspace(70, 80, 10)},
            index=pd.date_range("2024-01-01", periods=10),
        )
        self.assertEqual(len(build_simple_returns(prices, 2)), len(prices) - 1)

    def test_insufficient_history_rejected(self):
        prices = pd.DataFrame({"A": [1, 2]}, index=pd.date_range("2024-01-01", periods=2))
        with self.assertRaisesRegex(ValueError, "Insufficient aligned history"):
            build_simple_returns(prices)


class MathematicalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.returns = pd.DataFrame(
            rng.normal(0, [0.01, 0.02], size=(252, 2)), columns=["A", "B"]
        )
        self.weights = np.array([0.6, 0.4])

    def test_one_asset_volatility(self):
        one = self.returns[["A"]]
        result = calculate_parametric_var(one, np.array([1.0]), 100)
        self.assertAlmostEqual(
            result.attrs["daily_portfolio_volatility"], one["A"].std(ddof=1)
        )

    def test_value_scaling_confidence_and_horizon(self):
        base = calculate_parametric_var(self.returns, self.weights, 100)
        doubled = calculate_parametric_var(self.returns, self.weights, 200)
        np.testing.assert_allclose(base["Percentage VaR"], doubled["Percentage VaR"])
        np.testing.assert_allclose(doubled["Monetary VaR"], 2 * base["Monetary VaR"])
        one_day = base[base["Horizon Days"] == 1].set_index("Confidence Level")
        ten_day = base[base["Horizon Days"] == 10].set_index("Confidence Level")
        self.assertGreater(one_day.loc[0.99, "Percentage VaR"], one_day.loc[0.95, "Percentage VaR"])
        np.testing.assert_allclose(
            ten_day["Percentage VaR"], one_day["Percentage VaR"] * np.sqrt(10)
        )
        self.assertEqual(len(base), 4)

    def test_permutation_invariance_and_manual_variance(self):
        result = calculate_parametric_var(self.returns, self.weights, 100)
        permuted = calculate_parametric_var(
            self.returns[["B", "A"]], self.weights[::-1], 100
        )
        np.testing.assert_allclose(result["Percentage VaR"], permuted["Percentage VaR"])
        covariance = self.returns.cov(ddof=1).to_numpy()
        manual_sigma = np.sqrt(self.weights @ covariance @ self.weights)
        self.assertAlmostEqual(result.attrs["daily_portfolio_volatility"], manual_sigma)

    def test_perfect_hedge_zero_volatility(self):
        values = np.linspace(-0.02, 0.02, 252)
        returns = pd.DataFrame({"A": values, "B": -values})
        with self.assertWarns(RuntimeWarning):
            result = calculate_parametric_var(returns, np.array([0.5, 0.5]), 100)
        np.testing.assert_allclose(result["Percentage VaR"], 0, atol=1e-10)


class BacktestTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(21)
        self.returns = pd.DataFrame(
            rng.normal(0, [0.01, 0.012], size=(280, 2)),
            index=pd.date_range("2024-01-01", periods=280, freq="B"),
            columns=["A", "B"],
        )
        self.weights = np.array([0.7, 0.3])

    def test_window_boundaries_record_count_and_summary(self):
        backtest = rolling_var_backtest(
            self.returns, self.weights, estimation_window=252, backtest_days=20
        )
        self.assertEqual(len(backtest), 20)
        self.assertTrue((backtest["Estimation Count"] == 252).all())
        first_position = len(self.returns) - 20
        self.assertEqual(backtest.iloc[0]["Estimation End"], self.returns.index[first_position - 1])
        self.assertEqual(backtest.index[0], self.returns.index[first_position])
        summary = summarize_backtest(backtest)
        self.assertEqual(summary.loc[0, "Exception Count"], int(backtest["Exception 95%"].sum()))
        self.assertAlmostEqual(
            summary.loc[0, "Observed Exception Rate"],
            backtest["Exception 95%"].sum() / len(backtest),
        )

    def test_exception_rule_is_strict(self):
        backtest = rolling_var_backtest(
            self.returns, self.weights, estimation_window=252, backtest_days=1
        )
        threshold = -backtest.iloc[0]["VaR 95%"]
        expected = backtest.iloc[0]["Realized Return"] < threshold
        self.assertEqual(bool(backtest.iloc[0]["Exception 95%"]), bool(expected))


if __name__ == "__main__":
    unittest.main()
