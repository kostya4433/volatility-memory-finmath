"""Synthetic checks for matched-horizon diagnostics; no empirical inputs used."""
import copy
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from diagnose_adequacy_v07 import (
    acf_profile, file_hash, json_hash, load_saved_returns, scalar_diagnostics,
    standardized_abs_quantiles, summary, select_candidate_rows, IDS,
)
from diagnose_horizons_v07 import aggregate_returns, horizon_volatility, matched_pairs, paired_max_t


class DiagnosticNumerics(unittest.TestCase):
    def test_tail_normalization_uses_sample_sd_and_is_affine_invariant(self):
        values = np.array([-8., -3., -1., 0., 1., 2., 4., 7., 13.])
        mean = math.fsum(values) / len(values)
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))
        sorted_z = sorted(abs((v - mean) / sd) for v in values)
        expected = []
        for p in [.9, .95, .975, .99]:
            position = (len(values) - 1) * p
            lower = int(position)
            expected.append(sorted_z[lower] + (position - lower) * (sorted_z[lower + 1] - sorted_z[lower]))
        np.testing.assert_allclose(standardized_abs_quantiles(values), expected, atol=1e-14)
        np.testing.assert_allclose(standardized_abs_quantiles(values * 37 + 271), expected, atol=1e-14)
        np.testing.assert_allclose(standardized_abs_quantiles(-values * 2 - 11), expected, atol=1e-14)
        with self.assertRaises(ValueError):
            standardized_abs_quantiles(np.ones(100))

    def test_acf_against_independent_full_sample_denominator(self):
        # A trend and asymmetric impulses distinguish this from lag-specific Pearson correlation.
        values = [math.sin(i / 5.) + .009 * i + (2 if i % 17 == 0 else 0) for i in range(120)]
        mean = math.fsum(values) / len(values)
        den = math.fsum((v - mean) ** 2 for v in values)
        reference = [math.fsum((values[i] - mean) * (values[i + lag] - mean)
                               for i in range(len(values) - lag)) / den for lag in range(1, 61)]
        np.testing.assert_allclose(acf_profile(values), reference, atol=2e-15, rtol=2e-14)
        scalar, raw, absolute = scalar_diagnostics(np.array(values) / 100)
        self.assertAlmostEqual(scalar['return_acf_1'], raw[0], places=14)
        self.assertAlmostEqual(scalar['abs_acf_1_5'], absolute[:5].mean(), places=14)
        with self.assertRaises(ValueError):
            acf_profile(np.ones(100))
        with self.assertRaises(ValueError):
            acf_profile(values, max_lag=120)

    def test_nonoverlapping_sums_and_annualization(self):
        values = np.array([.01, -.02, .03, -.04, .05, -.06, .07, -.08, .09, 100.])
        np.testing.assert_allclose(aggregate_returns(values, 3), [.02, -.05, .08], atol=1e-17, rtol=0)
        # Last enormous value must be discarded for h=3, rather than entering any block.
        sums = [.02, -.05, .08]
        mean = sum(sums) / len(sums)
        expected_variance = sum((x - mean) ** 2 for x in sums) / (len(sums) - 1)
        self.assertAlmostEqual(horizon_volatility(values, 3) ** 2, expected_variance * 252 / 3, places=14)
        self.assertAlmostEqual(horizon_volatility(values, 1), np.std(values, ddof=1) * math.sqrt(252), places=12)
        np.testing.assert_array_equal(aggregate_returns(np.arange(2000), 21),
                                      np.array([sum(range(k * 21, (k + 1) * 21)) for k in range(95)]))
        for bad in [0, -1, 1.5, True, 10]:
            with self.assertRaises(ValueError):
                aggregate_returns(values, bad)

    def test_sample_ranges_are_not_mean_intervals(self):
        sample = np.linspace(-2, 2, 501)
        result = summary(sample)
        self.assertLess(result['mean_ci95_descriptive'][1], result['individual_range'][1] / 5)
        self.assertAlmostEqual(result['range_probability'], .95)
        self.assertAlmostEqual(summary(sample, (.1, .9))['range_probability'], .8)


def synthetic_rows(n=4):
    base = {'steps': 2500, 'burn_in': 500, 'window': 20, 'exposure': 1.}
    rows = []
    for window in (10, 120):
        for rep in range(n):
            rows.append({'block': 'replication', 'scenario': 'baseline', 'window': str(window),
                         'exposure': '1.0', 'replication': str(rep), 'seed': str(900020000 + rep),
                         'run_id': f'replication-baseline-e1.00-w{window:03d}-r{rep:04d}',
                         'config_sha256': json_hash(dict(base, window=window)), 'status': 'ok', 'error': ''})
    return base, rows


class DiagnosticInputIntegrity(unittest.TestCase):
    def test_candidate_design_accepts_zero_padded_ids_and_complete_seed_blocks(self):
        design = {'candidate_ids': list(IDS), 'base_config': {'steps': 2500, 'window': 20, 'exposure': 1.},
                  'candidate_parameters': {str(c): {'kappa': .001 * (c + 1)} for c in IDS}}
        rows = []
        for candidate in IDS:
            config = dict(design['base_config'], **design['candidate_parameters'][str(candidate)], steps=2009)
            for rep in range(40):
                rows.append({'stage': 'validation', 'candidate_id': str(candidate), 'replication': str(rep),
                             'seed': str(940100000 + rep), 'window': '20', 'exposure': '1.0',
                             'run_id': f'validation-c{candidate:02d}-w020-r{rep:03d}',
                             'config_sha256': json_hash(config), 'status': 'ok', 'error': ''})
        selected = select_candidate_rows(list(reversed(rows)), design)
        self.assertEqual(list(selected), list(IDS))
        self.assertEqual(selected[4][0]['run_id'], 'validation-c04-w020-r000')
        for bad in [rows[:-1], rows + [rows[0]]]:
            with self.assertRaises(ValueError):
                select_candidate_rows(bad, design)

    def test_pairing_uses_ids_and_seeds_not_csv_position(self):
        base, rows = synthetic_rows()
        pairs = matched_pairs(list(reversed(rows)), base, expected_repetitions=4)
        self.assertEqual([a['replication'] for a, _ in pairs], ['0', '1', '2', '3'])
        self.assertTrue(all(a['seed'] == b['seed'] for a, b in pairs))
        # Unrelated robustness rows may coexist, but cannot replace a missing baseline row.
        extra = copy.deepcopy(rows[0]); extra['block'] = 'robustness'
        self.assertEqual(len(matched_pairs(rows + [extra], base, expected_repetitions=4)), 4)
        cases = [rows[:-1], rows + [copy.deepcopy(rows[0])]]
        for field, value in [('seed', '900020999'), ('status', 'failed'), ('error', 'simulation failed'),
                             ('config_sha256', 'bad'), ('run_id', 'wrong')]:
            changed = copy.deepcopy(rows); changed[0][field] = value; cases.append(changed)
        changed = copy.deepcopy(rows); changed[-1] = copy.deepcopy(changed[-2]); cases.append(changed)
        for bad in cases:
            with self.subTest(case=bad):
                with self.assertRaises(ValueError):
                    matched_pairs(bad, base, expected_repetitions=4)

    def test_hash_identity_and_saved_metric_corruption_abort(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'path.npz'
            returns = np.sin(np.arange(100) / 7) * .001
            prices = 100 * np.exp(np.r_[0., np.cumsum(returns)])
            np.savez(path, log_returns=returns, prices=prices)
            metrics, _, _ = scalar_diagnostics(returns)
            row = {'trajectory_file': 'path.npz', 'trajectory_sha256': file_hash(path), 'run_id': 'synthetic', **metrics}
            actual, error = load_saved_returns(folder, row, 100)
            np.testing.assert_array_equal(actual, returns)
            self.assertLess(error, 2e-12)
            wrong = dict(row, tail_q99=42)
            with self.assertRaises(ArithmeticError):
                load_saved_returns(folder, wrong, 100)
            with self.assertRaises(ValueError):
                load_saved_returns(folder, row, 99)
            with path.open('ab') as handle:
                handle.write(b'corrupted')
            with self.assertRaises(ValueError):
                load_saved_returns(folder, row, 100)


class JointBootstrap(unittest.TestCase):
    def test_shared_resamples_and_joint_critical_against_independent_loop(self):
        n, b, seed = 80, 317, 812
        x = np.arange(n) / n + np.sin(np.arange(n))
        matrix = np.column_stack((x, 3 * x + 7, np.cos(np.arange(n) / 7)))
        result, maxima = paired_max_t(matrix, repetitions=b, seed=seed)
        reference = []
        rng = np.random.Generator(np.random.PCG64(seed))
        for _ in range(b):
            sample = matrix[rng.integers(0, n, size=n)]
            ts = []
            for col in range(3):
                sample_values = [float(v) for v in sample[:, col]]
                mean = math.fsum(sample_values) / n
                se = math.sqrt(math.fsum((v - mean) ** 2 for v in sample_values) / (n - 1) / n)
                reference_mean = math.fsum(map(float, matrix[:, col])) / n
                ts.append(abs((mean - reference_mean) / se))
            reference.append(max(ts))
        np.testing.assert_allclose(maxima, reference, rtol=1e-12, atol=1e-12)
        critical = sorted(reference)[math.ceil(.95 * (b - 1))]
        self.assertAlmostEqual(result['critical_value'], critical, places=12)
        intervals = np.array(result['joint_ci95'])
        np.testing.assert_allclose(intervals[1], 3 * intervals[0] + 7, atol=1e-12)
        self.assertEqual(result['invalid_draws_dropped'], 0)
        np.testing.assert_array_equal(maxima, paired_max_t(matrix, b, seed)[1])

    def test_constant_columns_and_nonfinite_data(self):
        values = np.column_stack((np.arange(100), np.zeros(100), np.ones(100) * 2))
        result, _ = paired_max_t(values, repetitions=30, seed=11)
        self.assertEqual(result['constant_columns'], [False, True, True])
        self.assertEqual(result['joint_ci95'][1], [0., 0.])
        self.assertEqual(result['joint_ci95'][2], [2., 2.])
        values[0, 0] = np.nan
        with self.assertRaises(ValueError):
            paired_max_t(values)


if __name__ == '__main__':
    unittest.main()
