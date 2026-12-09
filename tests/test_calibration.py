"""Cheap calibration contract tests using a fake simulator, never market results.

Original tests assisted by OpenAI tools, 2026-12-08.
"""

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from volmemory.calibration import assess_stylized_fact_gate, run_calibration
from volmemory.metrics import return_metrics


@dataclass(frozen=True)
class FakeConfig:
    kappa: float = 0.03
    beta: float = 0.006
    noise_sigma: float = 0.009
    window: int = 20
    exposure: float = 1.0
    steps: int = 100
    burn_in: int = 20
    n_agents: int = 100
    impact: float = 0.01
    annualization: float = 252.0


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        # Synthetic fixture is solely a unit-test input, never a data fallback.
        self.returns = np.random.default_rng(42).normal(0, 0.01, 100)
        self.target = return_metrics(self.returns)
        self.calls = []

    def runner(self, config, seed, record_series=False):
        self.calls.append((config, seed, record_series))
        metrics = dict(self.target)
        metrics["realized_volatility"] += abs(config.kappa - 0.03)
        return {"metrics": metrics}

    def calibrate(self, **kwargs):
        options = dict(candidate_count=3, repetitions=2, finalist_count=2, finalist_repetitions=3,
                       bootstrap_repetitions=8, bootstrap_block_length=10, seed=12,
                       simulation_runner=self.runner)
        options.update(kwargs)
        return run_calibration(FakeConfig(), self.returns, **options)

    def test_seed_sets_are_unique_and_confirmatory_range_is_untouched(self):
        report = self.calibrate()
        screening = [seed for group in report["seed_sets"]["screening"] for seed in group]
        finalists = [seed for group in report["seed_sets"]["finalists"] for seed in group]
        self.assertEqual(len(set(screening + finalists)), len(screening + finalists))
        self.assertTrue(min(screening + finalists) >= 6_000_000_000_000_000)
        self.assertEqual(report["best_candidate_id"], 0)

    def test_only_three_coefficients_change_and_finalists_have_required_length(self):
        report = self.calibrate()
        for config, _, record_series in self.calls:
            self.assertEqual(config.window, 20)
            self.assertEqual(config.exposure, 1)
            self.assertEqual(config.impact, 0.01)
            self.assertFalse(record_series)
        for record in report["finalists"]:
            self.assertGreaterEqual(record["config"]["steps"], 2500)
            self.assertGreaterEqual(record["config"]["burn_in"], 500)
        self.assertFalse(report["success"])
        self.assertIn("Only 3", report["stylized_fact_gate"]["unresolved"][0])

    def test_nonbaseline_window_or_extra_fitted_parameter_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "baseline"):
            run_calibration(replace(FakeConfig(), window=10), self.returns, simulation_runner=self.runner)
        with self.assertRaisesRegex(ValueError, "Only kappa"):
            self.calibrate(parameter_bounds={"impact": (0.001, 0.1)})

    def test_failed_replications_are_recorded_and_not_replaced(self):
        def broken(config, seed, record_series=False):
            raise RuntimeError("Intentional fixture failure")
        report = self.calibrate(simulation_runner=broken)
        self.assertIsNone(report["best_config"])
        self.assertFalse(report["success"])
        self.assertEqual(report["invalid_candidate_fraction_screening"], 1)
        self.assertEqual(report["screening"][0]["invalid_repetitions"], 2)
        self.assertEqual(len(report["screening"][0]["runs"]), 2)

    def test_nonfinite_metric_disqualifies_candidate(self):
        def invalid(config, seed, record_series=False):
            return {"metrics": dict(self.target, abs_acf_1_5=float("nan"))}
        report = self.calibrate(simulation_runner=invalid)
        self.assertIsNone(report["best_config"])
        self.assertEqual(report["screening"][0]["runs"][0]["error_type"], "ValueError")

    def test_return_acf_is_diagnostic_and_does_not_change_objective(self):
        def diagnostics_differ(config, seed, record_series=False):
            return {"metrics": dict(self.target, return_acf_1=0.9)}
        report = self.calibrate(simulation_runner=diagnostics_differ)
        self.assertNotIn("return_acf_1", report["objective"]["moment_keys"])
        self.assertEqual(report["objective"]["diagnostic_only_keys"], ["return_acf_1"])
        for record in report["screening"]:
            self.assertAlmostEqual(record["objective"], 0.0)
            self.assertAlmostEqual(record["mean_metrics"]["return_acf_1"], 0.9)

    def test_report_is_strict_json_and_matches_saved_result(self):
        with tempfile.TemporaryDirectory() as directory:
            report = self.calibrate(output_dir=directory)
            json.dumps(report, allow_nan=False)
            self.assertEqual(json.loads((Path(directory) / "calibration_report.json").read_text()), report)
            self.assertTrue((Path(directory) / "calibrated_config.json").exists())

    def test_positive_kurtosis_cannot_replace_failed_clustering_gate(self):
        target = dict(self.target, excess_kurtosis=5.0, abs_acf_1_5=0.2)
        runs = [dict(target, abs_acf_1_5=-0.1) for _ in range(30)]
        gate = assess_stylized_fact_gate(target, {"abs_acf_1_5": [0.1, 0.3], "excess_kurtosis": [4, 6]}, runs)
        self.assertTrue(gate["facts"]["excess_kurtosis"]["passed"])
        self.assertFalse(gate["passed"])


if __name__ == "__main__":
    unittest.main()
