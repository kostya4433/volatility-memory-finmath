"""Engineering tests of v0.5 interventions, not additional economic experiments.

The full-horizon regression intentionally checks arrays/accounting against the
frozen implementation. It does not estimate or report a window-effect ensemble.
"""

from dataclasses import replace
import json
import math
from pathlib import Path
import unittest

import numpy as np

from volmemory.black_scholes import call_delta
from volmemory.config import MarketConfig
from volmemory.experimental_v05 import MechanismIntervention, run_mechanism
from volmemory.market import run_simulation


ROOT = Path(__file__).resolve().parents[1]


def small_config(**overrides):
    values = dict(n_fundamental=3, n_momentum=3, n_noise=3, n_hedgers=4,
                  steps=90, burn_in=20, window=5, maturity_days=9,
                  two_stage=True, correlation_strength=.8, contract_size=.05)
    values.update(overrides)
    return MarketConfig(**values)


class MechanismV05Tests(unittest.TestCase):
    def test_exact_frozen_baseline_parity_three_full_horizon_paths(self):
        cfg = MarketConfig.from_dict(json.loads((ROOT / 'configs/baseline.json').read_text()))
        self.assertEqual(cfg.steps, 2500)
        for seed in (82507001, 82507002, 82507003):
            with self.subTest(seed=seed):
                legacy = run_simulation(cfg, seed, record_series=True)
                current = run_mechanism(cfg, seed)
                self.assertEqual(current.metrics, legacy.metrics)
                for key, value in legacy.diagnostics.items():
                    self.assertEqual(current.diagnostics[key], value, key)
                for key, value in legacy.series.items():
                    np.testing.assert_array_equal(current.series[key], value, err_msg=key)

    def test_no_impact_keeps_window_prices_exact_and_hedges_active(self):
        cfg = small_config(steps=180, burn_in=130, window=10)
        mode = MechanismIntervention(hedge_impact=0)
        short = run_mechanism(cfg, 82507101, mode)
        long = run_mechanism(replace(cfg, window=120), 82507101, mode)
        for key in ('prices', 'returns', 'noise_correlations', 'base_returns',
                    'fundamental_orders', 'momentum_orders', 'noise_orders'):
            np.testing.assert_array_equal(short.series[key], long.series[key], err_msg=key)
        np.testing.assert_array_equal(short.series['returns'], short.series['base_returns'])
        np.testing.assert_array_equal(short.series['hedge_returns'], 0.0)
        self.assertGreater(short.series['total_units'].sum(), 0.0)
        self.assertGreater(short.diagnostics['option_issuances'], 0)
        self.assertFalse(np.array_equal(short.series['hedge_orders'], long.series['hedge_orders']))
        self.assertEqual(short.diagnostics['random_tape_sha256'], long.diagnostics['random_tape_sha256'])

    def test_fixed_sigma_window_identity_includes_contracts_and_accounts(self):
        cfg = small_config(steps=180, burn_in=130, window=10)
        fixed = MechanismIntervention(sigma_mode='fixed')
        first = run_mechanism(cfg, 82507102, fixed)
        second = run_mechanism(replace(cfg, window=120), 82507102, fixed)
        for key in first.series:
            np.testing.assert_array_equal(first.series[key], second.series[key], err_msg=key)
        np.testing.assert_array_equal(first.series['estimated_volatility'], cfg.initial_sigma)
        self.assertEqual(first.metrics, second.metrics)
        self.assertEqual(first.diagnostics['sigma_floor_hits'], 0)

    def test_donor_sigma_and_correlation_reconstructed_from_past_only(self):
        cfg = small_config()
        donor = run_mechanism(cfg, 82507103, MechanismIntervention(hedge_impact=0))
        returns = donor.series['returns']
        mode = MechanismIntervention(sigma_source='donor', correlation_source='donor')
        result = run_mechanism(cfg, 82507103, mode, returns)
        expected_sigma = [cfg.initial_sigma if t < cfg.window else
                          max(cfg.sigma_floor, np.std(returns[t-cfg.window:t], ddof=1)
                              * math.sqrt(cfg.annualization)) for t in range(cfg.steps)]
        np.testing.assert_array_equal(result.series['estimated_volatility'], expected_sigma)
        np.testing.assert_array_equal(result.series['noise_correlations'], donor.series['noise_correlations'])
        np.testing.assert_array_equal(result.series['perceived_variance'], donor.series['perceived_variance'])
        variance = cfg.initial_sigma**2 / cfg.annualization
        for t in range(cfg.steps):
            expected_rho = cfg.correlation_strength / (cfg.n_noise - 1) / (
                1 + math.exp(-cfg.correlation_slope * (variance / cfg.correlation_threshold - 1)))
            self.assertAlmostEqual(result.series['noise_correlations'][t], expected_rho, places=14)
            variance = cfg.uncertainty_memory * variance + (1-cfg.uncertainty_memory) * returns[t]**2
        self.assertFalse(np.array_equal(result.series['returns'], returns))
        self.assertEqual(result.diagnostics['random_tape_sha256'], donor.diagnostics['random_tape_sha256'])

    def test_future_donor_changes_cannot_change_current_or_previous_decisions(self):
        cfg = small_config()
        donor = np.linspace(-.025, .02, cfg.steps)
        altered = donor.copy()
        cut = 40
        altered[cut:] = .07
        for sigma_source, correlation_source in (('donor', 'own'), ('own', 'donor'), ('donor', 'donor')):
            mode = MechanismIntervention(sigma_source=sigma_source, correlation_source=correlation_source)
            first = run_mechanism(cfg, 82507104, mode, donor)
            second = run_mechanism(cfg, 82507104, mode, altered)
            for key in ('returns', 'estimated_volatility', 'noise_correlations', 'hedge_orders'):
                np.testing.assert_array_equal(first.series[key][:cut+1], second.series[key][:cut+1], err_msg=key)
            np.testing.assert_array_equal(first.series['prices'][:cut+2], second.series['prices'][:cut+2])

    def test_all_history_modes_preserve_accounts_with_interest(self):
        cfg = small_config(risk_free_rate=.03, hedge_every=3)
        donor = run_mechanism(cfg, 82507105, MechanismIntervention(hedge_impact=0)).series['returns']
        for eta, sigma_source, correlation_source in ((0,'own','own'), (1,'own','own'),
                                                     (1,'donor','own'), (1,'own','donor'),
                                                     (1,'donor','donor')):
            result = run_mechanism(cfg, 82507105, MechanismIntervention(
                hedge_impact=eta, sigma_source=sigma_source, correlation_source=correlation_source), donor)
            s = result.series
            expected = cfg.n_agents * cfg.initial_cash * np.exp(
                cfg.risk_free_rate * np.arange(cfg.steps+1) / cfg.annualization)
            np.testing.assert_allclose(s['cash'].sum(axis=1) + s['reserve_cash'], expected, rtol=2e-12, atol=1e-8)
            np.testing.assert_allclose(s['stock_holdings'].sum(axis=1) + s['reserve_stock'], 0, atol=1e-12)
            self.assertGreater(result.diagnostics['option_settlements'], 0)

    def test_return_variance_and_inventory_identities_in_every_impact_mode(self):
        cfg = small_config()
        for eta in (0, 1):
            result = run_mechanism(cfg, 82507106, MechanismIntervention(hedge_impact=eta))
            s = result.series
            np.testing.assert_allclose(s['returns'], s['base_returns'] + s['hedge_returns'], rtol=0, atol=1e-15)
            np.testing.assert_allclose(s['raw_hedge_returns'], cfg.price_impact * np.diff(s['dealer_holdings']), rtol=0, atol=1e-15)
            for begin, end in ((0,cfg.steps),(cfg.burn_in,cfg.steps),(17,63)):
                expected = eta * cfg.price_impact * (s['dealer_holdings'][end] - s['dealer_holdings'][begin])
                self.assertAlmostEqual(math.fsum(s['hedge_returns'][begin:end]), expected, places=14)
            r, b, h = [s[key][cfg.burn_in:] for key in ('returns','base_returns','hedge_returns')]
            center = lambda a: a - math.fsum(a)/len(a)
            reconstructed = (math.fsum(center(b)**2) + math.fsum(center(h)**2)
                             + 2 * math.fsum(center(b)*center(h))) / (len(r)-1)
            self.assertAlmostEqual(reconstructed, math.fsum(center(r)**2)/(len(r)-1), places=16)
            self.assertLess(abs(result.diagnostics['variance_decomposition_error']), 1e-15)
            self.assertLess(abs(result.diagnostics['hedge_telescoping_error']), 1e-14)
            self.assertLessEqual(np.max(np.abs(s['raw_hedge_returns'])), cfg.price_impact*cfg.n_hedgers*cfg.contract_size*cfg.exposure + 1e-15)

    def test_compact_turnover_recovers_original_metric(self):
        cfg = small_config()
        result = run_mechanism(cfg, 82507107)
        denominator = cfg.analysis_steps * cfg.n_hedgers * cfg.contract_size * cfg.exposure * cfg.initial_price
        self.assertAlmostEqual(result.series['rebalance_dollars'][cfg.burn_in:].sum()/denominator,
                               result.metrics['hedge_turnover'], places=15)
        self.assertAlmostEqual(result.series['total_dollars'][cfg.burn_in:].sum()/denominator,
                               result.metrics['hedge_turnover_total'], places=15)
        np.testing.assert_allclose(result.series['dealer_holdings'],
                                   result.series['stock_holdings'][:,-cfg.n_hedgers:].sum(axis=1), atol=1e-15)

    def test_local_gain_matches_finite_difference_of_explicit_stage(self):
        cfg = small_config()
        result = run_mechanism(cfg, 82507108)
        s, t = result.series, 37
        strike = s['option_strikes'][t]
        tau = s['option_remaining_days'][t] / cfg.annualization
        sigma = s['estimated_volatility'][t]
        old = s['stock_holdings'][t,-cfg.n_hedgers:]
        q = cfg.contract_size * cfg.exposure
        x = math.log(s['intermediate_prices'][t])
        def stage(z):
            delta = call_delta(math.exp(z), strike, tau, sigma, cfg.risk_free_rate)
            return z + cfg.price_impact * float((q*delta-old).sum())
        bump = 1e-6
        derivative = (stage(x+bump)-stage(x-bump))/(2*bump)
        self.assertAlmostEqual(derivative, 1+s['gamma_gain'][t], places=7)
        sigma_bump = 1e-6
        vanna = q * float((call_delta(math.exp(x),strike,tau,sigma+sigma_bump,cfg.risk_free_rate)
                          - call_delta(math.exp(x),strike,tau,sigma-sigma_bump,cfg.risk_free_rate)).sum())/(2*sigma_bump)
        self.assertAlmostEqual(vanna, s['aggregate_vanna'][t], places=7)
        for key in ('gamma_gain','potential_gamma_gain','aggregate_vanna','inverse_sigma'):
            self.assertTrue(np.all(np.isfinite(s[key])))

    def test_gamma_gain_masks_non_rebalancing_dealers(self):
        cfg = small_config(hedge_every=7, maturity_days=17)
        result = run_mechanism(cfg, 82507109)
        s = result.series
        skipped = [t for t in range(cfg.steps) if t % cfg.hedge_every and not s['option_events'][t].any()]
        self.assertTrue(skipped)
        np.testing.assert_array_equal(s['gamma_gain'][skipped], 0)
        self.assertGreater(float(s['potential_gamma_gain'][skipped].sum()), 0)

    def test_input_validation_and_no_record_mode(self):
        for fields in ({'hedge_impact':.5},{'hedge_impact':True},{'sigma_mode':'future'},
                       {'sigma_source':'future'},{'correlation_source':'future'}):
            with self.assertRaises(ValueError):
                MechanismIntervention(**fields)
        cfg = small_config()
        mode = MechanismIntervention(sigma_source='donor')
        for invalid in (None, np.zeros(3), np.zeros((cfg.steps,1)), np.full(cfg.steps,np.nan)):
            with self.assertRaises(ValueError):
                run_mechanism(cfg, 82507110, mode, invalid)
        result = run_mechanism(cfg, 82507110, record_series=False)
        self.assertIsNone(result.series)
        self.assertLess(abs(result.diagnostics['variance_decomposition_error']), 1e-15)


if __name__ == '__main__':
    unittest.main()
