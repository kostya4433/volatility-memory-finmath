"""AI-assisted original tests, OpenAI tools, 2026-12-08.

References: https://doi.org/10.1086/260062 and
https://doi.org/10.2307/2171927. These are engineering checks of conservation,
causality and contractual mechanics, NOT tests of the research hypotheses.
"""

from dataclasses import replace
import unittest

import numpy as np

from volmemory.config import MarketConfig
from volmemory.market import SimulationError, run_simulation


def small_config(**overrides):
    parameters = dict(n_fundamental=3, n_momentum=3, n_noise=2, n_hedgers=2,
                      steps=80, burn_in=20, window=5, maturity_days=9)
    parameters.update(overrides)
    return MarketConfig(**parameters)


class MarketTests(unittest.TestCase):
    def test_configuration_round_trip_and_production_gate(self):
        cfg = small_config()
        self.assertEqual(MarketConfig.from_dict(cfg.to_dict()), cfg)
        cfg.validate()
        with self.assertRaises(ValueError):
            cfg.validate(production=True)
        MarketConfig().validate(production=True)
        with self.assertRaises(ValueError):
            MarketConfig.from_dict({"window_typo": 20})
        with self.assertRaises(ValueError):
            replace(cfg, burn_in=cfg.window)

    def test_cash_and_stock_conserved_at_every_step(self):
        result = run_simulation(small_config(), 1234, record_series=True)
        s = result.series
        np.testing.assert_allclose(s["cash"].sum(axis=1) + s["reserve_cash"],
                                   s["expected_total_cash"], atol=1e-7, rtol=0)
        np.testing.assert_allclose(s["stock_holdings"].sum(axis=1)
                                   + s["reserve_stock"], 0, atol=1e-12)
        self.assertLess(result.diagnostics["max_abs_cash_conservation_error"], 1e-7)
        self.assertLess(result.diagnostics["max_abs_stock_conservation_error"], 1e-12)

    def test_financing_keeps_expected_total_cash_accounting(self):
        cfg = small_config(risk_free_rate=0.03)
        result = run_simulation(cfg, 101, record_series=True)
        expected = cfg.n_agents * cfg.initial_cash * np.exp(
            cfg.risk_free_rate * cfg.steps / cfg.annualization)
        self.assertAlmostEqual(result.diagnostics["expected_total_cash"], expected,
                               places=6)
        self.assertLess(result.diagnostics["max_abs_cash_conservation_error"], 1e-7)

    def test_exact_reproducibility(self):
        first = run_simulation(small_config(), 4321, True)
        second = run_simulation(small_config(), 4321, True)
        self.assertEqual(first.metrics, second.metrics)
        self.assertEqual(first.diagnostics, second.diagnostics)
        np.testing.assert_array_equal(first.series["prices"], second.series["prices"])

    def test_hedgers_buy_stock_against_short_calls_and_premiums_transfer(self):
        cfg = small_config(n_fundamental=0, n_momentum=0, n_noise=1,
                           n_hedgers=1, noise_sigma=0)
        result = run_simulation(cfg, 1, True)
        s = result.series
        premium = s["option_premiums"][0, 0]
        shares = s["hedge_orders"][0, 0]
        self.assertGreater(premium, 0)
        self.assertGreater(shares, 0)
        self.assertLess(shares, cfg.contract_size * cfg.exposure)
        self.assertAlmostEqual(s["cash"][1, 0], cfg.initial_cash - premium)
        self.assertAlmostEqual(s["cash"][1, 1], cfg.initial_cash + premium
                               - shares * s["execution_prices"][0])

    def test_volatility_uses_past_returns_only(self):
        cfg = small_config()
        result = run_simulation(cfg, 9, True)
        s = result.series
        np.testing.assert_array_equal(s["estimated_volatility"][:cfg.window],
                                      np.full(cfg.window, cfg.initial_sigma))
        for t in (cfg.window, cfg.window + 1, 50):
            expected = max(cfg.sigma_floor, np.std(
                s["returns"][t - cfg.window:t], ddof=1)
                * np.sqrt(cfg.annualization))
            self.assertAlmostEqual(s["estimated_volatility"][t], expected, places=14)
        longer = run_simulation(replace(cfg, steps=110), 9, True)
        np.testing.assert_array_equal(s["prices"], longer.series["prices"][:cfg.steps + 1])
        other_window = run_simulation(replace(cfg, window=10), 9, True)
        np.testing.assert_array_equal(s["prices"][:cfg.window + 1],
                                      other_window.series["prices"][:cfg.window + 1])

    def test_zero_exposure_prices_identical_across_windows(self):
        cfg = small_config(exposure=0)
        short = run_simulation(cfg, 55, True)
        long = run_simulation(replace(cfg, window=15), 55, True)
        np.testing.assert_array_equal(short.series["prices"], long.series["prices"])
        self.assertEqual(short.metrics["hedge_turnover"], 0)
        self.assertEqual(short.diagnostics["option_issuances"], 0)
        self.assertEqual(short.diagnostics["total_option_premiums"], 0)
        self.assertFalse(short.series["option_events"].any())
        self.assertFalse(short.series["hedge_orders"].any())

    def test_staggered_expiry_and_strikes_fixed_until_renewal(self):
        cfg = small_config(maturity_days=9)
        result = run_simulation(cfg, 73, True)
        s = result.series
        for dealer, first_expiry in enumerate((9, 5)):
            expected_dates = [0] + list(range(first_expiry, cfg.steps, cfg.maturity_days))
            np.testing.assert_array_equal(np.flatnonzero(s["option_events"][:, dealer]),
                                          expected_dates)
            for start, stop in zip(expected_dates, expected_dates[1:] + [cfg.steps]):
                np.testing.assert_allclose(s["option_strikes"][start:stop, dealer],
                                           s["prices"][start], atol=0, rtol=0)
            for event_t in expected_dates[1:]:
                old_strike = s["option_strikes"][event_t - 1, dealer]
                expected_payoff = cfg.contract_size * cfg.exposure * max(
                    s["prices"][event_t] - old_strike, 0)
                self.assertAlmostEqual(s["option_settlements"][event_t, dealer],
                                       expected_payoff)

    def test_turnover_excludes_individual_rollover_events(self):
        cfg = small_config()
        result = run_simulation(cfg, 65, True)
        s = result.series
        dollars = np.abs(s["hedge_orders"]) * s["execution_prices"][:, None]
        dollars = dollars[cfg.burn_in:]
        regular = dollars * (~s["option_events"][cfg.burn_in:])
        denominator = (cfg.analysis_steps * cfg.n_hedgers * cfg.contract_size
                       * cfg.exposure * cfg.initial_price)
        self.assertAlmostEqual(result.metrics["hedge_turnover"], regular.sum() / denominator)
        self.assertAlmostEqual(result.metrics["hedge_turnover_total"], dollars.sum() / denominator)

    def test_contract_expiring_at_horizon_is_settled_without_renewal(self):
        cfg = small_config(steps=81, maturity_days=9)
        result = run_simulation(cfg, 73, True)
        s = result.series
        self.assertEqual(result.diagnostics["terminal_option_settlements"], 1)
        self.assertTrue(s["terminal_option_events"][0])
        expected = cfg.contract_size * cfg.exposure * max(
            s["prices"][-1] - s["option_strikes"][-1, 0], 0)
        self.assertAlmostEqual(s["terminal_option_settlements"][0], expected)
        dealer_index = result.diagnostics["option_hedger_indices"][0]
        expected_cash = (s["cash"][-2, dealer_index]
                         + s["option_premiums"][-1, 0]
                         - s["option_settlements"][-1, 0]
                         - s["hedge_orders"][-1, 0] * s["execution_prices"][-1]
                         - expected)
        self.assertAlmostEqual(s["cash"][-1, dealer_index], expected_cash)
        self.assertEqual(result.diagnostics["option_issuances"],
                         int(s["option_events"].sum()))
        self.assertEqual(result.diagnostics["option_settlements"],
                         int(s["option_events"].sum()) - cfg.n_hedgers + 1)

    def test_zero_orders_and_constant_price_are_valid_debug_case(self):
        cfg = small_config(exposure=0, noise_sigma=0, kappa=0, beta=0)
        result = run_simulation(cfg, 44, True)
        np.testing.assert_array_equal(result.series["prices"],
                                      np.full(cfg.steps + 1, cfg.initial_price))
        self.assertEqual(result.metrics["realized_volatility"], 0)
        self.assertTrue(np.isnan(result.metrics["excess_kurtosis"]))

    def test_numerical_explosion_fails_instead_of_clipping(self):
        cfg = small_config(n_fundamental=0, n_momentum=0, n_noise=1,
                           n_hedgers=1, contract_size=1e6, noise_sigma=0)
        with self.assertRaises(SimulationError) as caught:
            run_simulation(cfg, 0)
        self.assertEqual(caught.exception.diagnostics["step"], 0)
        self.assertIn("no clipping", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
