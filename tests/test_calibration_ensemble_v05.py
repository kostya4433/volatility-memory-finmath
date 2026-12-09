"""Frozen audit contracts; synthetic fixtures only, no economic research runs."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('calibration_ensemble_v05', ROOT / 'scripts/calibration_ensemble_v05.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class CalibrationEnsembleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = json.loads((ROOT / 'configs/calibration_ensemble_v05.json').read_text())
        cls.tasks = audit.make_tasks(cls.design)

    def target_rows(self):
        values = {**self.design['target_moments'], 'return_acf_1': 0.0}
        return [{'status': 'ok', **values} for _ in range(40)]

    def test_exact_budget_all_candidates_and_seed_independence(self):
        self.assertEqual(len(self.tasks), 1600)
        self.assertEqual(len({t['run_id'] for t in self.tasks}), 1600)
        groups = {}
        for task in self.tasks:
            groups.setdefault((task['stage'], task['candidate_id']), []).append(task)
        for candidate in audit.IDS:
            self.assertEqual(len(groups['train', candidate]), 40)
            self.assertEqual(len(groups['validation', candidate]), 40)
            self.assertEqual(len(groups['effect', candidate]), 80)
        by_stage = {stage: {t['seed'] for t in self.tasks if t['stage'] == stage}
                    for stage in ('train', 'validation', 'effect')}
        self.assertEqual(len(set.union(*by_stage.values())), 120)
        for stage in by_stage:
            for candidate in audit.IDS:
                self.assertEqual({t['seed'] for t in groups[stage, candidate]}, by_stage[stage])
        for rep in range(40):
            pairs = [t for t in self.tasks if t['stage'] == 'effect' and t['replication'] == rep]
            self.assertEqual(len(pairs), 20)
            self.assertEqual(len({t['seed'] for t in pairs}), 1)

    def test_only_declared_parameters_and_stage_fields_change(self):
        allowed = {'kappa', 'beta', 'noise_sigma', 'window', 'steps', 'burn_in', 'exposure'}
        for task in self.tasks:
            for key, value in self.design['base_config'].items():
                if key not in allowed:
                    self.assertEqual(task['config'][key], value)
            self.assertEqual(task['config_sha256'], audit.canonical_hash(task['config']))
            expected_n = 2000 if task['stage'] == 'effect' else 1509
            self.assertEqual(task['config']['steps'] - task['config']['burn_in'], expected_n)

    def test_frozen_budget_and_candidate_mutations_rejected(self):
        changed = copy.deepcopy(self.design)
        changed['stages'][0]['repetitions'] = 41
        with self.assertRaisesRegex(ValueError, 'stage'):
            audit.make_tasks(changed)
        changed = copy.deepcopy(self.design)
        changed['candidate_ids'] = changed['candidate_ids'][:-1]
        with self.assertRaisesRegex(ValueError, 'candidate'):
            audit.make_tasks(changed)

    def test_exact_targets_pass_but_tail_failure_cannot_be_compensated(self):
        rows = self.target_rows()
        self.assertTrue(audit.assess_gate(rows, self.design)['passed'])
        scale = self.design['objective']['scales']['excess_kurtosis']
        for row in rows:
            row['excess_kurtosis'] += 2.01 * scale
        result = audit.assess_gate(rows, self.design)
        self.assertFalse(result['passed'])
        self.assertEqual(result['failure_reasons'], ['excess_kurtosis'])
        self.assertTrue(result['moments']['realized_volatility']['passed'])

    def test_mc_uncertainty_is_part_of_tolerance(self):
        rows = self.target_rows()
        scale = self.design['objective']['scales']['excess_kurtosis']
        for i, row in enumerate(rows):
            row['excess_kurtosis'] += scale * (1.9 + (-1 if i % 2 else 1))
        result = audit.assess_gate(rows, self.design)
        self.assertLess(abs(result['moments']['excess_kurtosis']['error']), 2 * scale)
        self.assertFalse(result['moments']['excess_kurtosis']['passed'])

    def test_failed_or_nonfinite_row_disqualifies_without_survivor_loss(self):
        for replacement in ({'status': 'failed'}, {'status': 'ok', 'excess_kurtosis': float('nan')}):
            rows = self.target_rows()
            rows[0].update(replacement)
            result = audit.assess_gate(rows, self.design)
            self.assertFalse(result['passed'])
            self.assertIsNone(result['objective'])
            self.assertEqual(result['valid_runs'], 39)

    def test_raw_acf_guard_is_explicit_and_not_a_target_match(self):
        rows = self.target_rows()
        for row in rows:
            row['return_acf_1'] = -.18
        result = audit.assess_gate(rows, self.design)
        self.assertFalse(result['passed'])
        self.assertEqual(result['failure_reasons'], ['return_acf_1'])
        self.assertAlmostEqual(result['objective'], 0.0, places=25)

    def test_incomplete_effect_pairs_have_no_inferential_interval(self):
        result = audit.effect_summary([.01] * 39)
        self.assertFalse(result['complete_prespecified_pairs'])
        self.assertIsNone(result['mean_ci95'])
        self.assertIsNone(result['mcse'])
        self.assertAlmostEqual(result['mean'], .01)
        self.assertIsNotNone(audit.effect_summary([.01] * 40)['mean_ci95'])

    def test_saved_path_audit_detects_changed_csv_metric(self):
        task = copy.deepcopy(self.tasks[0])
        task['config'].update(steps=150, burn_in=130)
        returns = np.random.default_rng(16).normal(0, .01, 20)
        path = dict(log_returns=returns, prices=100*np.exp(np.r_[0., np.cumsum(returns)]),
                    rebalance_dollars=np.arange(20.), total_dollars=2*np.arange(20.),
                    rebalance_units=np.ones(20))
        values = audit.independent_path_metrics(path, task['config'])
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            np.savez(out / 'fixture.npz', **path)
            row = dict(run_id=task['run_id'], status='ok', trajectory_file='fixture.npz', **values)
            report = audit.audit_saved_paths({task['run_id']: row}, [task], out)
            self.assertEqual(report['saved_paths_reopened'], 1)
            self.assertEqual(report['saved_metric_values_recomputed'], len(audit.METRICS))
            row['realized_volatility'] += .01
            with self.assertRaisesRegex(ValueError, 'Saved metric disagreement'):
                audit.audit_saved_paths({task['run_id']: row}, [task], out)

    def test_rank_bootstrap_resamples_shared_blocks_not_each_candidate(self):
        # Identical candidate vectors must have exactly zero paired loss gap.
        values = np.random.default_rng(42).normal(size=(40, 3))
        result = audit.rank_bootstrap({50: values, 46: values.copy()}, np.zeros(3), np.ones(3), 101, 200)
        self.assertEqual([r['win_frequency'] for r in result['ranking']], [.5, .5])
        self.assertEqual(result['differences_from_50'][1]['bootstrap_ci95'], [0.0, 0.0])
        self.assertEqual(result, audit.rank_bootstrap({50: values, 46: values.copy()}, np.zeros(3), np.ones(3), 101, 200))

    def test_failure_diagnostics_are_retained_without_running_engine(self):
        from volmemory.market import SimulationError
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(audit, 'run_simulation', side_effect=SimulationError('fixture', {'step': 7})):
                row = audit.execute_task((self.tasks[0], folder))
        self.assertEqual(row['status'], 'failed')
        self.assertEqual(json.loads(row['failure_diagnostics_json']), {'step': 7})
        self.assertEqual(row['trajectory_file'], '')
        self.assertEqual(row['seed'], self.tasks[0]['seed'])

    def test_resume_keeps_failures_and_rejects_seed_mutation_or_duplicate(self):
        task = self.tasks[0]
        failure = {key: value for key, value in task.items() if key != 'config'}
        failure.update(status='failed', error='fixture')
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            csv_path = out / 'runs.csv'
            def save(rows):
                with csv_path.open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=audit.COLUMNS)
                    writer.writeheader()
                    writer.writerows(rows)
            save([failure])
            existing = audit.read_saved_rows(csv_path, self.tasks, out)
            self.assertIn(task['run_id'], existing)
            self.assertEqual(existing[task['run_id']]['status'], 'failed')
            save([{**failure, 'seed': task['seed'] + 1}])
            with self.assertRaisesRegex(ValueError, 'coordinate'):
                audit.read_saved_rows(csv_path, self.tasks, out)
            save([failure, failure])
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                audit.read_saved_rows(csv_path, self.tasks, out)


if __name__ == '__main__':
    unittest.main()
