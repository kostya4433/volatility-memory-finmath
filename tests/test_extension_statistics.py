"""Synthetic arithmetic/integrity tests; no agent-based market is simulated.

Original test implementation, AI-assisted by OpenAI tools, 2026-12-09.
"""

from __future__ import annotations

import copy
from contextlib import redirect_stdout
from io import StringIO
from decimal import Decimal, localcontext
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy import integrate, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_extension as ext


def fixture(repetitions=50, robustness_repetitions=40):
    base = {"window": 20, "exposure": 1.0, "steps": 2500, "burn_in": 500, "kappa": .02, "noise_sigma": .005}
    groups = []
    for i, exposure in enumerate(ext.EXPOSURES):
        groups.append({"block": "replication", "scenario": "baseline", "repetitions": repetitions, "seed_base": 2_000_000 + i * 10_000, "overrides": {}, "configurations": [{"exposure": exposure, "window": w} for w in (ext.WINDOWS if exposure == 1 else (10, 120))]})
    for scenario, override in (("baseline", {}), ("kappa_minus", {"kappa": .016}), ("noise_plus", {"noise_sigma": .006})):
        groups.append({"block": "robustness", "scenario": scenario, "repetitions": robustness_repetitions, "seed_base": 910_000_000, "overrides": override, "configurations": [{"exposure": 1.0, "window": w} for w in (10, 120)]})
    groups.append({"block": "control", "scenario": "zero_exposure", "repetitions": 30, "seed_base": 920_000_000, "overrides": {}, "configurations": [{"exposure": 0.0, "window": w} for w in (10, 120)]})
    design = {"base_config": base, "groups": groups, "bootstrap_repetitions": 200, "bootstrap_seed": 904002}
    return design, frame_for_design(design)


def frame_for_design(design):
    rows = ext.expected_rows(design).to_dict("records")
    for row in rows:
        z = np.random.default_rng(row["seed"]).normal(size=6)
        exposure = row["exposure"]
        d = .003 + .004 * (exposure - 1) + .0008 * z[1]
        if row["scenario"] == "kappa_minus":
            d += -.001 + .0003 * z[3]
        elif row["scenario"] == "noise_plus":
            d += .001 + .0004 * z[4]
        weight = (120 - row["window"]) / 110
        if exposure == 0:
            d = 0
        turnover = .06 + .002 * z[2] + weight * (.005 + .001 * z[3]) if exposure else 0
        row.update(
            run_id=f"{row['block']}:{row['scenario']}:{exposure}:{row['window']}:{row['replication']}",
            status="ok", error="", realized_volatility=.18 + .007 * z[0] + exposure * .02 + weight * d,
            hedge_turnover=turnover, hedge_turnover_total=turnover + .01 if exposure else 0,
            unit_hedge_turnover=.04 if exposure else 0, tail_q99=.03, tail_expected_shortfall_99=.04,
            max_drawdown=.2, excess_kurtosis=1.5, abs_acf_1_5=.2, return_acf_1=.01,
        )
    return pd.DataFrame(rows)


class ExtensionArithmeticTests(unittest.TestCase):
    def test_exact_beta_logtail_matches_nonunderflowing_scipy_tails(self):
        for statistic, df in ((1., 5), (10., 49), (10., 499), (50., 499), (80., 499), (20., 2498)):
            reference = stats.t.sf(statistic, df)
            self.assertGreater(reference, 0)
            self.assertAlmostEqual(ext.positive_student_logtail_beta(statistic, df), np.log(reference), delta=2e-10)
            stable = ext.stable_student_tail(statistic, df)
            if reference >= 1e-280:
                self.assertEqual(stable["p_value"], reference)
                self.assertEqual(stable["log_tail_method"], "log_scipy_sf")
            else:
                self.assertAlmostEqual(stable["log_p_value"], np.log(reference), delta=2e-10)
                self.assertEqual(stable["log_tail_method"], "incomplete_beta_log_identity")
            self.assertFalse(stable["p_value_underflow"])
        for statistic in (-100., -2., 0.):
            stable = ext.stable_student_tail(statistic, 499)
            self.assertEqual(stable["p_value"], stats.t.sf(statistic, 499))

    def test_extreme_student_logtail_has_independent_decimal_reference(self):
        # Half-integer beta normalization can be computed without SciPy's
        # betaln/gamma routines; the hypergeometric sum is evaluated termwise
        # with Decimal, not with SciPy hyp2f1 or a new runtime dependency.
        with localcontext() as context:
            context.prec = 75
            a, x = Decimal('249.5'), Decimal(499) / Decimal(10499)
            pi = Decimal('3.141592653589793238462643383279502884197169399375105820974944592307816406286')
            beta = Decimal(math.factorial(498)) * pi / (Decimal(4)**249 * Decimal(math.factorial(249))**2)
            term = total = Decimal(1)
            for j in range(1, 200):
                term *= (a + j - 1) * (Decimal('.5') + j - 1) * x / ((a + j) * j)
                total += term
            probability = Decimal('.5') * (a * x.ln()).exp() * total / (a * beta)
            reference_log = float(probability.ln())
        result = ext.stable_student_tail(100., 499)
        self.assertAlmostEqual(result["log_p_value"], reference_log, delta=2e-10)
        self.assertTrue(np.isfinite(result["log_p_value"]))
        self.assertTrue(result["p_value_underflow"])
        self.assertEqual(result["p_value_display"], '<1e-300')
        self.assertLess(result["log_p_value"], np.log(1e-300))
        self.assertNotEqual(result["p_value_display"], '0')

    def test_log_space_holm_preserves_order_for_underflowing_probabilities(self):
        np.testing.assert_allclose(np.exp(ext.holm_log_adjust(np.log([.01, .04, .03]))), [.03, .06, .06])
        logs = np.array([-800., -900., -2.])
        expected = [-800 + np.log(2), -900 + np.log(3), -2.]
        np.testing.assert_allclose(ext.holm_log_adjust(logs), expected)
        self.assertTrue(np.isfinite(ext.holm_log_adjust(logs)).all())
        with self.assertRaises(ValueError):
            ext.holm_log_adjust([-np.inf, -.1])

    def test_large_df_tiny_tail_matches_scaled_density_quadrature(self):
        # A tiny tail with x=nu/(nu+t^2) about .86 also uses the fallback.
        # Integrate the Student density after u=t*exp(z/nu), independently
        # of the incomplete-beta/hypergeometric representation.
        statistic, df = 40., 10000.
        log_ratio = np.log(statistic**2 / df)
        at_zero = np.logaddexp(0., log_ratio)
        def scaled_integrand(z):
            density_ratio = -(df + 1) / 2 * (np.logaddexp(0., log_ratio + 2 * z / df) - at_zero)
            return np.exp(density_ratio + z / df)
        integral, _ = integrate.quad(scaled_integrand, 0, np.inf, epsabs=1e-11, epsrel=1e-11)
        reference = stats.t.logpdf(statistic, df) + np.log(statistic / df) + np.log(integral)
        result = ext.stable_student_tail(statistic, df)
        self.assertAlmostEqual(result["log_p_value"], reference, delta=5e-10)
        self.assertEqual(result["log_tail_method"], "incomplete_beta_log_identity")
        ordinary = ext.stable_student_tail(1., 499)
        self.assertEqual(ordinary["log_tail_method"], "log_scipy_sf")
        self.assertTrue(np.isfinite(ordinary["log_p_value"]))

    def test_balanced_hc3_matches_independent_matrix_sandwich(self):
        rng = np.random.default_rng(413)
        n = 7
        outcomes = np.vstack([.001 + .004 * (e - 1) + rng.normal(0, .001 * e, n) for e in ext.EXPOSURES])
        means, errors = outcomes.mean(axis=1), outcomes.std(axis=1, ddof=1) / np.sqrt(n)
        slope, se = ext.balanced_hc3_from_groups(means, errors, n)
        e = np.repeat(ext.EXPOSURES, n)
        x = np.column_stack([np.ones(len(e)), e - 1]); y = outcomes.ravel()
        inv = np.linalg.inv(x.T @ x); beta = np.linalg.lstsq(x, y, rcond=None)[0]
        residual = y - x @ beta; h = np.diag(x @ inv @ x.T)
        covariance = inv @ x.T @ np.diag((residual / (1 - h))**2) @ x @ inv
        self.assertAlmostEqual(slope, beta[1], places=14)
        self.assertAlmostEqual(se, np.sqrt(covariance[1, 1]), places=14)
        vector_slopes, vector_errors = ext.balanced_hc3_from_groups(np.vstack([means, 2 * means]), np.vstack([errors, 2 * errors]), n)
        np.testing.assert_allclose(vector_slopes, [slope, 2 * slope])
        np.testing.assert_allclose(vector_errors, [se, 2 * se])

    def test_studentized_interval_uses_inverted_pivots_and_reports_mc_error(self):
        pivots = np.linspace(-2, 4, 2000)
        result = ext.studentized_interval(10., 2., 10 + pivots * 3, np.full(2000, 3.))
        expected = [10 - 2 * np.quantile(pivots, .975), 10 - 2 * np.quantile(pivots, .025)]
        np.testing.assert_allclose(result["confidence_interval"], expected)
        self.assertEqual(result["status"], "estimated")
        for key in ("mc_interval_for_lower_endpoint", "mc_interval_for_upper_endpoint"):
            self.assertLessEqual(result[key][0], result[key][1])
        self.assertEqual(result["invalid_bootstrap_draws"], 0)

    def test_joint_bootstrap_preserves_shared_columns(self):
        x = np.arange(30, dtype=float)
        means, errors = ext.bootstrap_means_matrix(np.column_stack([x, x + 7]), 200, np.random.default_rng(22))
        np.testing.assert_allclose(means[:, 1] - means[:, 0], 7.)
        np.testing.assert_allclose(errors[:, 1], errors[:, 0])

    def test_max_t_family_respects_perfect_dependence_and_degeneracy(self):
        rng = np.random.default_rng(113)
        values = rng.normal(size=2000)
        one = ext.simultaneous_intervals([2.], [1.], (2 + values)[:, None], np.ones((2000, 1)), ["first"], "one")
        two = ext.simultaneous_intervals([2., 4.], [1., 2.], np.column_stack([2 + values, 4 + 2 * values]), np.tile([1., 2.], (2000, 1)), ["first", "second"], "two")
        self.assertAlmostEqual(one["critical_value"], two["critical_value"])
        self.assertEqual(two["family_size"], 2)
        bad = ext.simultaneous_intervals([2., 0.], [1., 0.], np.ones((2000, 2)), np.ones((2000, 2)), ["first", "zero"], "two")
        self.assertEqual(bad["status"], "not_estimable")
        self.assertEqual(bad["family_size"], 2)
        degenerate = ext.studentized_interval(1., .1, np.ones(200), np.zeros(200))
        self.assertEqual(degenerate["status"], "not_estimable")
        self.assertEqual(degenerate["invalid_bootstrap_draws"], 200)


class ExtensionDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design, cls.frame = fixture()

    def test_complete_followup_matches_scipy_and_preserves_named_families(self):
        result = ext.analyze_extension(self.frame, self.design)
        self.assertEqual(result["status"], "complete_followup", result["issues"])
        rep = result["replication"]
        rows = self.frame.loc[(self.frame.block == "replication") & (self.frame.exposure == 1)]
        wide = rows.pivot(index="seed", columns="window", values="realized_volatility")
        reference = stats.ttest_rel(wide[10], wide[120], alternative="greater")
        self.assertAlmostEqual(rep["tests"]["H1"]["statistic"], reference.statistic)
        self.assertAlmostEqual(rep["tests"]["H1"]["p_value"], reference.pvalue)
        self.assertEqual(set(rep["tests"]), {"H1", "H2", "H3"})
        self.assertEqual(rep["simultaneous_exposure_intervals"]["family_size"], 5)
        self.assertEqual(result["robustness"]["simultaneous_shift_intervals"]["family_size"], 2)
        self.assertEqual([x["pairs_per_exposure"] for x in rep["fixed_prefix_convergence"]], [50])
        self.assertNotIn("p_value", rep["fixed_prefix_convergence"][0]["H1"])
        self.assertTrue(result["control"]["passed"])
        self.assertFalse(result["primary_tests_use_old_sample"])
        self.assertEqual(result["quick_summary"]["robustness_simultaneous_shifts_excluding_zero"], 2)
        self.assertEqual(result["quick_summary"]["status"], "complete_followup")
        for hypothesis, factor in (("H1", 100), ("H2", 1), ("H3", 100)):
            quick = result["quick_summary"]["primary_tests"][hypothesis]
            self.assertEqual(quick["status"], "estimated")
            self.assertEqual(quick["ci_units"], rep["tests"][hypothesis]["effect_units"])
            self.assertAlmostEqual(quick["reporting_effect"], factor * quick["effect_size"])
            for kind in ("t_hc3", "bootstrap_t"):
                np.testing.assert_allclose(quick["reporting_confidence_interval_" + kind], factor * np.asarray(quick["confidence_interval_" + kind]))
        self.assertEqual([x["window"] for x in rep["window_summary"]], list(ext.WINDOWS))
        for row in rep["window_summary"]:
            values = rows.loc[rows.window == row["window"], "realized_volatility"]
            self.assertAlmostEqual(row["realized_volatility"]["mc_standard_error"], values.std(ddof=1) / np.sqrt(len(values)))
        json.dumps(result, allow_nan=False)

    def test_large_synthetic_replication_keeps_tiny_p_values_in_log_space(self):
        design, frame = fixture(repetitions=500)
        result = ext.analyze_extension(frame, design)
        self.assertEqual(result["status"], "complete_followup", result["issues"])
        h2 = result["replication"]["tests"]["H2"]
        self.assertEqual(h2["degrees_of_freedom"], 499)
        self.assertTrue(h2["p_value_underflow"])
        self.assertTrue(np.isfinite(h2["log_p_value"]))
        self.assertTrue(np.isfinite(h2["log_p_value_holm"]))
        self.assertGreaterEqual(h2["log_p_value_holm"], h2["log_p_value"])
        self.assertTrue(h2["reject_h0_holm"])
        quick = result["quick_summary"]["primary_tests"]["H2"]
        self.assertEqual(quick["p_value_display"], '<1e-300')
        self.assertEqual(quick["p_value_holm_display"], '<1e-300')
        json.dumps(result, allow_nan=False)

    def test_row_shuffle_does_not_change_bootstrap_or_paired_robustness(self):
        first = ext.analyze_extension(self.frame, self.design)
        second = ext.analyze_extension(self.frame.sample(frac=1, random_state=32), self.design)
        self.assertEqual(first, second)
        robust = first["robustness"]["scenario_effects"]
        for record in robust:
            if record["scenario"] != "baseline":
                # Common variation in D cancels in the scenario-minus-baseline
                # contrast; it must not be treated as two independent samples.
                self.assertLess(record["paired_shift_from_baseline"]["standard_error"], record["standard_error"])

    def test_missing_failed_duplicate_and_hash_corruption_block_all_inference(self):
        variants = [self.frame.iloc[:-1].copy(), pd.concat([self.frame, self.frame.iloc[:1]], ignore_index=True)]
        failed = self.frame.copy(); failed.loc[0, "status"] = "failed"; variants.append(failed)
        bad_hash = self.frame.copy(); bad_hash.loc[0, "config_sha256"] = "incorrect"; variants.append(bad_hash)
        mismatched_seed = self.frame.copy(); mismatched_seed.loc[0, "seed"] += 1; variants.append(mismatched_seed)
        for frame in variants:
            with self.subTest(rows=len(frame)):
                result = ext.analyze_extension(frame, self.design)
                self.assertEqual(result["status"], "blocked")
                self.assertNotIn("replication", result)
                self.assertTrue(result["issues"])

    def test_cross_exposure_or_block_seed_reuse_and_unpaired_scenarios_block(self):
        for kind in ("exposure", "block", "robustness"):
            design = copy.deepcopy(self.design)
            if kind == "exposure":
                design["groups"][1]["seed_base"] = design["groups"][0]["seed_base"]
            elif kind == "block":
                for group in design["groups"]:
                    if group["block"] == "robustness":
                        group["seed_base"] = design["groups"][2]["seed_base"]
            else:
                design["groups"][-2]["seed_base"] += 500
            result = ext.analyze_extension(frame_for_design(design), design)
            self.assertEqual(result["status"], "blocked", kind)

    def test_control_failure_is_not_reported_as_complete(self):
        frame = self.frame.copy()
        bad = (frame.block == "control") & (frame.window == 10) & (frame.replication == 0)
        frame.loc[bad, "realized_volatility"] += .001
        result = ext.analyze_extension(frame, self.design)
        self.assertEqual(result["status"], "incomplete_followup")
        self.assertFalse(result["control"]["passed"])
        self.assertEqual(result["quick_summary"]["status"], "incomplete_followup")

    def test_degenerate_registered_bootstrap_family_cannot_claim_completion(self):
        frame = self.frame.copy()
        # Retain every registered row, but remove variation in the scenario
        # shift. The entire two-component family must remain unresolved.
        robust = frame.loc[frame.block == "robustness"]
        baseline = robust.loc[robust.scenario == "baseline"].set_index(["replication", "window"])
        mask = (frame.block == "robustness") & (frame.scenario == "kappa_minus")
        for i, row in frame.loc[mask].iterrows():
            frame.loc[i, "realized_volatility"] = baseline.loc[(row.replication, row.window), "realized_volatility"]
        result = ext.analyze_extension(frame, self.design)
        self.assertEqual(result["status"], "incomplete_followup", result["issues"])
        family = result["robustness"]["simultaneous_shift_intervals"]
        self.assertEqual(family["status"], "not_estimable")
        self.assertEqual(family["family_size"], 2)
        self.assertIsNone(result["quick_summary"]["robustness_simultaneous_shifts_excluding_zero"])

    def test_old_sample_only_enters_separate_precision_comparison(self):
        original = ext.analyze_extension(self.frame, self.design)
        old = {"tests": copy.deepcopy(original["replication"]["tests"])}
        for test in old["tests"].values():
            test["effect_size"] += .1
            test["standard_error"] *= 3
            test["confidence_interval"] = np.asarray(test["confidence_interval"]) * 3
        result = ext.analyze_extension(self.frame, self.design, old)
        self.assertEqual(result["replication"]["tests"], original["replication"]["tests"])
        self.assertAlmostEqual(result["replication"]["precision_vs_v03"]["H1"]["old_to_new_standard_error_ratio"], 3.)

    def test_degenerate_primary_test_with_old_analysis_remains_incomplete(self):
        normal = ext.analyze_extension(self.frame, self.design)
        old = {"tests": normal["replication"]["tests"]}
        for hypothesis, metric in (("H1", "realized_volatility"), ("H2", "hedge_turnover")):
            with self.subTest(hypothesis=hypothesis):
                frame = self.frame.copy()
                base = (frame.block == "replication") & (frame.exposure == 1)
                long = frame.loc[base & (frame.window == 120)].set_index("replication")
                for i, row in frame.loc[base & (frame.window == 10)].iterrows():
                    frame.loc[i, metric] = long.loc[row.replication, metric]
                result = ext.analyze_extension(frame, self.design, old)
                self.assertEqual(result["status"], "incomplete_followup", result["issues"])
                self.assertNotIn("KeyError", " ".join(result["issues"]))
                test = result["replication"]["tests"][hypothesis]
                self.assertEqual(test["status"], "not_estimable")
                self.assertIsNone(test["p_value"])
                comparison = result["replication"]["precision_vs_v03"][hypothesis]
                self.assertEqual(comparison["status"], "not_estimable")
                self.assertIsNone(comparison["new_standard_error"])
                self.assertIsNone(comparison["new_interval_width"])
                self.assertIsNone(comparison["old_to_new_standard_error_ratio"])
                self.assertIsNone(comparison["old_to_new_interval_width_ratio"])
                self.assertEqual(result["quick_summary"]["status"], "incomplete_followup")
                quick = result["quick_summary"]["primary_tests"][hypothesis]
                self.assertEqual(quick["status"], "not_estimable")
                self.assertTrue(quick["reason"])
                for kind in ("t_hc3", "bootstrap_t"):
                    self.assertIsNone(quick["confidence_interval_" + kind])
                    self.assertIsNone(quick["reporting_confidence_interval_" + kind])
                json.dumps(result, allow_nan=False)

    def test_cli_plots_constant_descriptive_window_without_invented_interval(self):
        frame = self.frame.copy()
        frame.loc[(frame.block == "replication") & (frame.exposure == 1) & (frame.window == 20), "realized_volatility"] = .2
        old = {"tests": ext.analyze_extension(self.frame, self.design)["replication"]["tests"]}
        with tempfile.TemporaryDirectory(prefix="extension-constant-window-") as name:
            directory = Path(name)
            (directory / "design.json").write_text(json.dumps(self.design))
            frame.to_csv(directory / "runs.csv", index=False)
            (directory / "manifest.json").write_text(json.dumps({"specification": {"design": self.design}}))
            (directory / "old").mkdir()
            (directory / "old/analysis.json").write_text(json.dumps(old))
            with redirect_stdout(StringIO()):
                code = ext.main(["--design", str(directory / "design.json"), "--runs", str(directory / "runs.csv"), "--old-analysis", str(directory / "old/analysis.json"), "--out", str(directory / "out")])
            self.assertEqual(code, 0)
            report = json.loads((directory / "out/analysis.json").read_text())
            self.assertEqual(report["status"], "complete_followup")
            window = next(row for row in report["replication"]["window_summary"] if row["window"] == 20)
            self.assertAlmostEqual(window["realized_volatility"]["mean"], .2)
            self.assertIsNone(window["realized_volatility"]["individual_t_confidence_interval"])
            self.assertEqual(len(list((directory / "out/figures").glob("*.png"))), 5)
            self.assertGreater((directory / "out/figures/windows_mean_se.png").stat().st_size, 10000)


if __name__ == "__main__":
    unittest.main()
