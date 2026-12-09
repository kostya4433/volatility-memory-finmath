"""Engineering tests for the new independent fixed-budget adapter.

Synthetic short paths only; none of these seeds is in the production ensemble.
AI-assisted implementation, OpenAI tools.
"""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
import run_precision_v07 as runner
from volmemory.verification_v07 import LEDGER_KEYS, audit_aggregate_ledger


class PrecisionDesignTests(unittest.TestCase):
    def setUp(self):
        self.design = json.loads((ROOT / 'configs/precision_v07.json').read_text())

    def test_locked_budget_and_unique_tasks(self):
        runner.validate_production_design(self.design)
        tasks = runner.make_tasks(self.design)
        self.assertEqual(len(tasks), 9600)
        self.assertEqual(len({t['run_id'] for t in tasks}), 9600)
        self.assertEqual({t['seed'] for t in tasks}, set(range(7100000000,7100000800)))
        self.assertTrue(all(t['run_id'].startswith('p07-') for t in tasks))
        for key in ('repetitions','seed_base','planned_runs'):
            changed=copy.deepcopy(self.design);changed[key]+=1
            with self.assertRaises(ValueError):
                runner.validate_production_design(changed)
        changed=copy.deepcopy(self.design);changed['base_config']['noise_sigma']*=1.01
        with self.assertRaises(ValueError):runner.validate_production_design(changed)

    def test_short_block_and_compact_ledger(self):
        design=copy.deepcopy(self.design)
        design.update(repetitions=2,planned_runs=24,seed_base=83507001)
        design['base_config'].update(steps=260,burn_in=130)
        tasks=runner.make_tasks(design)[:12]
        with tempfile.TemporaryDirectory() as folder:
            block=runner.execute_block((tasks,folder))
            self.assertEqual(block['controls']['status'],'ok',block['controls'])
            self.assertEqual(len(block['rows']),12)
            for row,task in zip(block['rows'],tasks):
                self.assertEqual(row['status'],'ok',row.get('error'))
                with np.load(Path(folder)/row['trajectory_file']) as path:
                    self.assertTrue(all(k in path for k in LEDGER_KEYS))
                    values=audit_aggregate_ledger(path,task['config'])
                    for key in runner.LEDGER_METRICS:self.assertEqual(row[key],values[key])
            self.assertEqual(len({row['random_tape_sha256'] for row in block['rows']}),1)
            # A completed failed block is retained on resume, not silently rerun.
            Path(folder,'blocks').mkdir()
            block['specification_sha256']='synthetic-specification'
            block['rows'][3]['status']='failed';block['rows'][3]['error']='synthetic retained failure'
            runner.atomic_json(Path(folder,'blocks/r0000.json'),block)
            completed,rows=runner.read_checkpoints(Path(folder),tasks,'synthetic-specification')
            self.assertEqual(completed,{0})
            self.assertEqual(rows[3]['status'],'failed')


if __name__ == '__main__':unittest.main()
