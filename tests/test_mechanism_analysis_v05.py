"""Independent numerical/design checks, not a selection of research outcomes.

Original AI-assisted implementation, OpenAI tools, 2026-12-09.
Only short engineering simulations and synthetic inference arrays are used.
"""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_mechanism_v05 as runner
import analyze_mechanism_v05 as analysis


def small_design(n=20):
    design = json.loads((ROOT / 'configs/mechanism_v05.json').read_text())
    design['repetitions'] = n
    design['planned_runs'] = n * 12
    design['base_config'].update(steps=150, burn_in=130)
    design['bootstrap']['repetitions'] = 127
    return design


def synthetic_rows(design):
    rng = np.random.default_rng(34901)
    d = rng.normal(.002, .004, size=(design['repetitions'], 4))
    rows = []
    for task in runner.make_tasks(design):
        row = {key: task[key] for key in runner.IDENTIFIERS}
        row.update({name: 0. for name in runner.METRICS + runner.DIAGNOSTIC_METRICS})
        row.update(status='ok', error='', block_control_status='ok', block_control_error='',
                   zero_impact_price_error=0., fixed_sigma_price_error=0., fixed_sigma_holdings_error=0.,
                   random_tape_sha256=f'{task["replication"]:064x}',
                   trajectory_file='not-present.npz', trajectory_sha256='0' * 64)
        row['realized_volatility'] = .2
        if task['scenario'].startswith('factorial') and task['window'] == 10:
            row['realized_volatility'] += d[task['replication'], 2 * task['a'] + task['b']]
        rows.append(row)
    return rows, d


class MechanismDesignTests(unittest.TestCase):
    def test_fixed_budget_and_common_donor(self):
        design = json.loads((ROOT / 'configs/mechanism_v05.json').read_text())
        tasks = runner.make_tasks(design)
        self.assertEqual(len(tasks), 2400)
        self.assertEqual(len({t['run_id'] for t in tasks}), 2400)
        for rep in (0, 199):
            block = [t for t in tasks if t['replication'] == rep]
            self.assertEqual(len(block), 12)
            self.assertEqual(sum(t['scenario'] == 'donor' for t in block), 1)
            self.assertEqual({t['seed'] for t in block}, {930000000 + rep})
            self.assertEqual(sum(t['scenario'].startswith('factorial') for t in block), 8)

    def test_exact_contrast_orientation_and_row_order(self):
        design = small_design()
        rows, expected = synthetic_rows(design)
        d, c = analysis.build_blocks(list(reversed(rows)), design)
        np.testing.assert_allclose(d, expected, rtol=0, atol=3e-17)
        np.testing.assert_allclose(c[:, 0], expected[:, 3] - expected[:, 1], atol=6e-17)
        np.testing.assert_allclose(c[:, 1], expected[:, 3] - expected[:, 2], atol=6e-17)
        np.testing.assert_allclose(c[:, 2], expected[:, 3] - expected[:, 2] - expected[:, 1] + expected[:, 0], atol=1e-16)

    def test_missing_failed_duplicate_mismatched_rows_rejected(self):
        design = small_design()
        rows, _ = synthetic_rows(design)
        cases = [rows[:-1], [rows[0], *rows[1:-1], rows[0]]]
        for key, value in [('status', 'failed'), ('seed', -1), ('task_sha256', 'x'),
                           ('block_control_status', 'failed'), ('realized_volatility', float('nan')),
                           ('telescoping_error', 1.)]:
            altered = copy.deepcopy(rows)
            altered[0][key] = value
            cases.append(altered)
        for case in cases:
            with self.assertRaises((ValueError, KeyError)):
                analysis.build_blocks(case, design)

    def test_csv_manifest_only_analysis_does_not_read_paths(self):
        design = small_design(40)
        rows, _ = synthetic_rows(design)
        tasks = runner.make_tasks(design)
        manifest = {'specification': {'design': design, 'design_sha256': runner.canonical_hash(design),
                    'task_design_sha256': runner.canonical_hash(tasks), 'planned_runs': len(tasks)}}
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / 'manifest.json').write_text(json.dumps(manifest))
            runner.atomic_csv(folder / 'runs.csv', rows)
            with patch.object(analysis, 'make_figure'):
                result = analysis.analyze(folder)
            self.assertEqual(result['path_audit'], {'performed': False})
            self.assertTrue((folder / 'seed_contrasts.csv').is_file())
            with self.assertRaises(ValueError):
                analysis.analyze(folder, audit_paths=True)


class MechanismBootstrapTests(unittest.TestCase):
    def test_matches_independent_scalar_block_bootstrap(self):
        d = np.random.default_rng(221).normal(size=(37, 4))
        c = d @ analysis.CONTRAST_MATRIX.T
        result = analysis.bootstrap_intervals(d, c, repetitions=151, seed=493, chunk_size=17)
        x = np.column_stack((d, c))
        rng = np.random.Generator(np.random.PCG64(493))
        reference = []
        for _ in range(151):
            sample = x[rng.integers(0, len(x), size=len(x))]
            reference.append((sample.mean(axis=0) - x.mean(axis=0)) / (sample.std(axis=0, ddof=1) / np.sqrt(len(x))))
        reference = np.array(reference)
        critical = np.sort(np.max(np.abs(reference[:, 4:]), axis=1))[int(np.ceil(.95 * (151 - 1)))]
        self.assertAlmostEqual(result['simultaneous_critical_value'], critical, places=12)
        for k, name in enumerate(analysis.C_NAMES):
            mean, se = c[:, k].mean(), c[:, k].std(ddof=1) / np.sqrt(len(c))
            np.testing.assert_allclose(result['primary_C'][name]['interval'], [mean - critical * se, mean + critical * se], atol=1e-14)
        one = analysis.bootstrap_intervals(d, c, repetitions=151, seed=493, chunk_size=151)
        self.assertEqual(result, one)

    def test_zero_effect_family_is_reported_as_degenerate(self):
        d = np.zeros((10, 4))
        result = analysis.bootstrap_intervals(d, d @ analysis.CONTRAST_MATRIX.T, repetitions=17)
        self.assertEqual(result['simultaneous_critical_value'], 0.)
        for value in result['primary_C'].values():
            self.assertEqual(value['interval'], [0., 0.])
            self.assertIsNone(value['excludes_zero'])
            self.assertEqual(value['status'], 'constant_observed_no_t_inference')

    def test_nonconstant_singular_bootstrap_and_nonfinite_rejected(self):
        d = np.array([[0., 0., 0., 0.], [1., 2., 4., 8.]])
        with self.assertRaises(ArithmeticError):
            analysis.bootstrap_intervals(d, d @ analysis.CONTRAST_MATRIX.T, repetitions=50)
        d[0, 0] = np.nan
        with self.assertRaises(ValueError):
            analysis.bootstrap_intervals(d, d @ analysis.CONTRAST_MATRIX.T, repetitions=50)


class MechanismPathTests(unittest.TestCase):
    def test_hand_constructed_path_variance_and_telescoping(self):
        cfg = small_design()['base_config']
        t = np.arange(cfg['steps'])
        r = .01 * np.sin(.37 * t) + np.linspace(-.001, .001, len(t))
        h = .25 + .2 * np.sin(.2 * np.arange(len(t) + 1))
        rh = cfg['price_impact'] * np.diff(h)
        units = np.abs(np.diff(h))
        path = dict(prices=100 * np.exp(np.r_[0., np.cumsum(r)]), returns=r,
                    base_returns=r-rh, hedge_returns=rh, dealer_holdings=h,
                    estimated_volatility=np.full(len(t), .2), noise_correlations=np.full(len(t), .1),
                    rebalance_units=units, rebalance_dollars=100*units,
                    total_units=2*units, total_dollars=200*units,
                    gamma_gain=np.ones(len(t))*.1, potential_gamma_gain=np.ones(len(t))*.1,
                    aggregate_vanna=np.sin(t), d2_positive_fraction=np.full(len(t), .5))
        result = runner.path_metrics(path, cfg, 1.)
        kept = r[cfg['burn_in']:]
        self.assertAlmostEqual(result['realized_volatility'], np.std(kept, ddof=1) * np.sqrt(252), places=14)
        self.assertAlmostEqual(result['annual_base_variance'] + result['annual_hedge_variance'] + result['annual_twice_covariance'], np.var(kept, ddof=1) * 252, places=14)
        self.assertAlmostEqual(result['hedge_cumulative_return'], .01 * (h[-1] - h[cfg['burn_in']]), places=15)
        path['hedge_returns'][3] += .01
        with self.assertRaises(ArithmeticError):
            runner.path_metrics(path, cfg, 1.)

    def test_short_engineering_block_paths_controls_and_resume(self):
        design = small_design(2)
        tasks = runner.make_tasks(design)
        block_tasks = [t for t in tasks if t['replication'] == 0]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / 'blocks').mkdir()
            block = runner.execute_block((block_tasks, folder))
            self.assertTrue(all(r['status'] == 'ok' for r in block['rows']), [r['error'] for r in block['rows']])
            self.assertEqual(block['controls']['status'], 'ok', block['controls'])
            for row in block['rows']:
                with np.load(out / row['trajectory_file']) as path:
                    self.assertEqual(set(path.files), set(runner.PATH_KEYS))
                    self.assertEqual(path['dealer_holdings'].shape, (151,))
                    metrics = runner.path_metrics(path, design['base_config'], row['hedge_impact_scale'])
                self.assertEqual(metrics['realized_volatility'], row['realized_volatility'])
            block['specification_sha256'] = 'locked'
            runner.atomic_json(out / 'blocks/r0000.json', block)
            completed, rows = runner.read_checkpoints(out, tasks, 'locked')
            self.assertEqual(completed, {0})
            self.assertEqual(len(rows), 12)
            with self.assertRaises(ValueError):
                runner.read_checkpoints(out, tasks, 'changed')
            (out / rows[0]['trajectory_file']).write_bytes(b'changed')
            with self.assertRaises(ValueError):
                runner.read_checkpoints(out, tasks, 'locked')

    def test_failed_rows_are_retained_without_replacement(self):
        tasks = [t for t in runner.make_tasks(small_design(2)) if t['replication'] == 0]
        with tempfile.TemporaryDirectory() as folder, patch.object(runner, 'engine_result', side_effect=ArithmeticError('injected failure')):
            block = runner.execute_block((tasks, folder))
        self.assertEqual(len(block['rows']), 12)
        self.assertTrue(all(r['status'] == 'failed' for r in block['rows']))
        self.assertEqual({r['seed'] for r in block['rows']}, {930000000})
        self.assertEqual(block['controls']['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
