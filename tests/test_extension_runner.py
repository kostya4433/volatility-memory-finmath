"""Engineering checks for the follow-up runner; no research outcomes selected.

Original test implementation, AI-assisted with OpenAI tools, 2026-12-09.
"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('extension_runner', ROOT / 'scripts/run_extension.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class ExtensionRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = json.loads((ROOT / 'configs/extension_design.json').read_text())
        cls.tasks = runner.make_tasks(cls.design)

    def test_fixed_budget_and_unique_rows(self):
        self.assertEqual(len(self.tasks), 10560)
        self.assertEqual(len({t['run_id'] for t in self.tasks}), 10560)

    def test_seed_blocks_are_disjoint_and_new(self):
        blocks = {b: {t['seed'] for t in self.tasks if t['block'] == b}
                  for b in ['replication', 'robustness', 'control']}
        self.assertFalse(blocks['replication'] & blocks['robustness'])
        self.assertFalse(blocks['replication'] & blocks['control'])
        self.assertFalse(blocks['robustness'] & blocks['control'])
        old = set(range(1000000, 1050000))
        self.assertFalse(set.union(*blocks.values()) & old)

    def test_scenarios_share_seed_pairs(self):
        seeds = {}
        for t in self.tasks:
            if t['block'] == 'robustness':
                seeds.setdefault(t['scenario'], set()).add(t['seed'])
        self.assertEqual(len(seeds), 20)
        self.assertTrue(all(s == seeds['baseline'] for s in seeds.values()))

    def test_new_path_metrics_match_hand_calculation(self):
        cfg = self.design['base_config']
        r = np.array([-.02, .01, -.01, .04, .02, -.03, .01, .03])
        prices = 100 * np.exp(np.r_[0, np.cumsum(r)])
        path = dict(log_returns=r, prices=prices, rebalance_dollars=np.arange(8.),
                    total_dollars=np.arange(8.) * 2, rebalance_units=np.ones(8))
        m = runner.independent_path_metrics(path, cfg)
        self.assertAlmostEqual(m['realized_volatility'], np.std(r, ddof=1)*np.sqrt(252))
        self.assertAlmostEqual(m['hedge_turnover'], 3.5 / 100)
        self.assertAlmostEqual(m['unit_hedge_turnover'], 1.)
        self.assertAlmostEqual(m['tail_expected_shortfall_99'], .04)
        self.assertAlmostEqual(m['max_drawdown'], 1-np.exp(-.03))

    def test_real_task_writes_auditable_path(self):
        task = self.tasks[0].copy()
        task['config'] = {**task['config'], 'steps': 150, 'burn_in': 130}
        task['config_sha256'] = runner.canonical_hash(task['config'])
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'paths').mkdir()
            row = runner.execute_task((task, folder))
            self.assertEqual(row['status'], 'ok', row['error'])
            path = Path(folder) / row['trajectory_file']
            self.assertEqual(row['trajectory_sha256'], runner.file_hash(path))
            with np.load(path) as arrays:
                self.assertEqual(len(arrays['log_returns']), 20)
                recalculated = runner.independent_path_metrics(arrays, task['config'])
            for name in runner.METRICS:
                self.assertEqual(recalculated[name], row[name])

    def test_error_retained_without_a_path(self):
        task = self.tasks[0].copy()
        task['config'] = {**task['config'], 'noise_sigma': -1}
        with tempfile.TemporaryDirectory() as folder:
            row = runner.execute_task((task, folder))
        self.assertEqual(row['status'], 'failed')
        self.assertIn('ValueError', row['error'])
        self.assertEqual(row['trajectory_file'], '')


if __name__ == '__main__':
    unittest.main()
