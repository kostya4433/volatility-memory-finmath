"""Independent reference-audit tests, AI-assisted by OpenAI tools, 2026-12-09.

The separate scalar oracle uses an absolute expiry calendar and math.erfc;
its numerical calculations do not import production pricing/metrics/market.
References: https://doi.org/10.1086/260062;
https://doi.org/10.1080/14697688.2016.1267391.
"""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from volmemory.config import MarketConfig
from volmemory.market import run_simulation

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("independent_engine_reference", ROOT / "scripts/audit_engine.py")
REFERENCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REFERENCE)


def audit_config(**changes):
    values = dict(steps=160, burn_in=130, window=20, two_stage=True,
                  correlation_strength=10.0, contract_size=.05,
                  kappa=.02, beta=.002, noise_sigma=.005364)
    values.update(changes)
    return MarketConfig(**values)


class EngineReferenceTests(unittest.TestCase):
    def test_reference_has_independent_hand_calculated_anchors(self):
        price, delta = REFERENCE.reference_call(100, 100, 252, .2, .05, 252)
        self.assertAlmostEqual(price, 10.450583572185565, places=11)
        self.assertAlmostEqual(delta, .6368306511756191, places=12)
        moments = REFERENCE.reference_moments(range(7), annualization=1)
        self.assertAlmostEqual(moments["realized_volatility"], np.sqrt(14/3), places=14)
        self.assertAlmostEqual(moments["excess_kurtosis"], -1.2, places=13)
        self.assertAlmostEqual(moments["return_acf_1"], 4/7, places=14)

    def test_corners_match_independent_trajectories(self):
        for index, (exposure, window) in enumerate(((.5,10),(.5,120),(1.5,10),(1.5,120))):
            with self.subTest(exposure=exposure, window=window):
                result = REFERENCE.compare_reference(audit_config(exposure=exposure, window=window), 82503000+index)
                self.assertLess(result["max_absolute_errors"]["prices"], 1e-8)
                self.assertEqual(result["max_absolute_errors"]["option_remaining_days"], 0)

    def test_one_day_expiry_shared_customers_and_non_daily_hedge(self):
        cfg = audit_config(n_fundamental=3,n_momentum=2,n_noise=2,n_hedgers=5,
                           correlation_strength=.8,steps=65,burn_in=20,window=7,
                           maturity_days=1,hedge_every=3,risk_free_rate=.03)
        oracle = REFERENCE.reference_simulation(cfg,82504001)
        self.assertTrue(oracle["series"]["option_events"].all())
        self.assertTrue(oracle["series"]["terminal_option_events"].all())
        np.testing.assert_array_equal(oracle["series"]["option_remaining_days"], 1)
        REFERENCE.compare_reference(cfg,82504001)

    def test_negative_rate_terminal_calendar_legacy_execution(self):
        cfg = audit_config(steps=63,burn_in=20,window=7,maturity_days=7,
                           hedge_every=3,risk_free_rate=-.03,two_stage=False,
                           correlation_strength=0)
        oracle = REFERENCE.reference_simulation(cfg,82504002)
        np.testing.assert_array_equal(np.flatnonzero(oracle["series"]["option_events"][:,0]),
                                      np.arange(0,63,7))
        self.assertTrue(oracle["series"]["terminal_option_events"][0])
        REFERENCE.compare_reference(cfg,82504002)

    def test_prices_greeks_and_independent_payoff_integrals(self):
        result = REFERENCE.check_greeks_and_prices()
        self.assertEqual(result["formula_grid_cases"], 189)
        self.assertEqual(len(result["independent_payoff_integrals"]),4)

    def test_units_future_horizon_and_zero_exposure_invariances(self):
        result = REFERENCE.check_invariances(audit_config(),82505000)
        self.assertTrue(result["future_horizon_prefix_exact"])
        self.assertTrue(result["zero_exposure_window_placebo_exact"])

    def test_reference_checker_rejects_a_corrupted_trajectory(self):
        def corrupted(*args, **kwargs):
            result = run_simulation(*args, **kwargs)
            result.series["returns"][10] += .001
            return result
        with patch("volmemory.market.run_simulation", side_effect=corrupted):
            with self.assertRaises(AssertionError):
                REFERENCE.compare_reference(audit_config(),82506000)

    def test_command_reports_failure_with_nonzero_exit(self):
        failure = {"status":"failed","checks":{},"failures":[{"check":"injected_mismatch"}]}
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/"audit.json"
            with patch.object(REFERENCE,"build_audit",return_value=failure), patch("sys.argv",["audit_engine.py","--out",str(output)]), patch("builtins.print"):
                self.assertEqual(REFERENCE.main(),1)
            saved=json.loads(output.read_text())
            self.assertEqual(saved["status"],"failed")
            self.assertEqual(saved["failures"][0]["check"],"injected_mismatch")


if __name__ == "__main__":
    unittest.main()
