"""AI-assisted original tests, OpenAI tools, 2026-12-08; revised 2026-12-09.

References: https://doi.org/10.1086/260062 and
https://doi.org/10.2307/2171927,
https://doi.org/10.1080/14697688.2016.1267391.
These are engineering checks of conservation,
causality and contractual mechanics, NOT tests of the research hypotheses.
"""

from dataclasses import replace
import unittest

import numpy as np

from volmemory.config import MarketConfig
from volmemory.market import SimulationError, run_simulation, equicorrelated_innovations
from volmemory.black_scholes import call_delta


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


def revised_small_config(**overrides):
    values = dict(steps=80, burn_in=20, window=5, two_stage=True,
                  correlation_strength=10.0, contract_size=0.05,
                  kappa=0.02, beta=0.002, noise_sigma=0.005364)
    values.update(overrides)
    return MarketConfig(**values)


class RevisedMarketTests(unittest.TestCase):
    def test_correlation_configuration_limits(self):
        revised_small_config().validate()
        for overrides in ({"correlation_strength": 20},
                          {"uncertainty_memory": 1},
                          {"correlation_threshold": 0},
                          {"two_stage": 1}):
            with self.assertRaises(ValueError):
                revised_small_config(**overrides)

    def test_each_stage_conserves_assets_and_uses_its_own_price(self):
        cfg = revised_small_config()
        result = run_simulation(cfg, 8899, True)
        s = result.series
        np.testing.assert_allclose(s["base_cash_conservation_error"], 0, atol=1e-7)
        np.testing.assert_allclose(s["base_stock_conservation_error"], 0, atol=1e-12)
        np.testing.assert_allclose(s["cash_conservation_error"], 0, atol=1e-7)
        np.testing.assert_allclose(s["stock_conservation_error"], 0, atol=1e-12)
        np.testing.assert_allclose(s["base_execution_prices"],
                                   np.sqrt(s["prices"][:-1] * s["intermediate_prices"]))
        np.testing.assert_allclose(s["hedge_execution_prices"],
                                   np.sqrt(s["intermediate_prices"] * s["prices"][1:]))
        np.testing.assert_array_equal(s["execution_prices"], s["hedge_execution_prices"])
        self.assertTrue(np.any(np.abs(s["base_execution_prices"]
                                      - s["hedge_execution_prices"]) > 1e-6))
        dealer_indices = np.array(result.diagnostics["option_hedger_indices"])
        customer_indices = np.array(result.diagnostics["option_customer_indices"])
        for step in range(cfg.steps):
            transfers = np.zeros(cfg.n_agents)
            option_transfer = s["option_premiums"][step] - s["option_settlements"][step]
            if step == cfg.steps - 1:
                option_transfer = option_transfer - s["terminal_option_settlements"]
            transfers[dealer_indices] += option_transfer
            np.add.at(transfers, customer_indices, -option_transfer)
            executions = np.full(cfg.n_agents, s["base_execution_prices"][step])
            executions[dealer_indices] = s["hedge_execution_prices"][step]
            share_changes = s["stock_holdings"][step + 1] - s["stock_holdings"][step]
            np.testing.assert_allclose(s["cash"][step + 1],
                                       s["cash"][step] + transfers - share_changes * executions,
                                       atol=1e-8, rtol=0)
        self.assertAlmostEqual(result.metrics["hedge_turnover_total"],
                               float((np.abs(s["hedge_orders"][cfg.burn_in:])
                                      * s["hedge_execution_prices"][cfg.burn_in:, None]).sum())
                               / (cfg.analysis_steps * cfg.n_hedgers * cfg.contract_size
                                  * cfg.exposure * cfg.initial_price))

    def test_dealers_observe_intermediate_but_not_final_price(self):
        cfg = revised_small_config()
        result = run_simulation(cfg, 8899, True)
        s = result.series
        expected_targets = cfg.contract_size * cfg.exposure * call_delta(
            s["intermediate_prices"][0], s["option_strikes"][0],
            s["option_remaining_days"][0] / cfg.annualization,
            cfg.initial_sigma, cfg.risk_free_rate)
        np.testing.assert_allclose(s["hedge_orders"][0], expected_targets,
                                   atol=1e-15, rtol=0)
        lookahead_targets = cfg.contract_size * cfg.exposure * call_delta(
            s["prices"][1], s["option_strikes"][0],
            s["option_remaining_days"][0] / cfg.annualization,
            cfg.initial_sigma, cfg.risk_free_rate)
        self.assertGreater(float(np.max(np.abs(lookahead_targets - expected_targets))), 1e-6)

    def test_uncertainty_and_dealer_sigma_are_both_lagged(self):
        cfg = revised_small_config()
        result = run_simulation(cfg, 1919, True)
        s = result.series
        expected_variance = cfg.initial_sigma ** 2 / cfg.annualization
        for step in range(cfg.steps):
            self.assertAlmostEqual(s["perceived_variance"][step], expected_variance, places=14)
            expected_variance = (cfg.uncertainty_memory * expected_variance
                                 + (1 - cfg.uncertainty_memory) * s["returns"][step] ** 2)
            if step >= cfg.window:
                expected_sigma = max(cfg.sigma_floor, np.std(
                    s["returns"][step - cfg.window:step], ddof=1)
                    * np.sqrt(cfg.annualization))
                self.assertAlmostEqual(s["estimated_volatility"][step], expected_sigma, places=14)
        longer = run_simulation(replace(cfg, steps=110), 1919, True)
        for key in ("prices", "noise_correlation", "perceived_variance"):
            length = len(s[key])
            np.testing.assert_array_equal(s[key], longer.series[key][:length])

    def test_correlated_noise_keeps_individual_variance_constant(self):
        # This samples the innovation transform, not a financial-model run.
        rng = np.random.default_rng(20261209)
        individual = rng.standard_normal((100000, 3))
        common = rng.standard_normal((100000, 1))
        for correlation in (0.0, 0.25, 0.75):
            innovations = equicorrelated_innovations(individual, common, correlation)
            covariance = np.cov(innovations, rowvar=False)
            np.testing.assert_allclose(np.diag(covariance), 1.0, atol=0.02)
            self.assertAlmostEqual(covariance[0, 1], correlation, delta=0.02)
            self.assertAlmostEqual(np.var(innovations.sum(axis=1), ddof=1),
                                   3 * (1 + 2 * correlation), delta=0.12)

    def test_revised_zero_exposure_placebo_and_reproducibility(self):
        cfg = revised_small_config(exposure=0)
        short = run_simulation(cfg, 27, True)
        long = run_simulation(replace(cfg, window=15), 27, True)
        repeated = run_simulation(cfg, 27, True)
        for key in ("prices", "noise_correlation", "intermediate_prices"):
            np.testing.assert_array_equal(short.series[key], long.series[key])
            np.testing.assert_array_equal(short.series[key], repeated.series[key])
        self.assertEqual(short.metrics["hedge_turnover"], 0)


if __name__ == "__main__":
    unittest.main()
