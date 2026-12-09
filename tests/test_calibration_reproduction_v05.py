"""Replay namespace/isolation regressions. No economic simulations run."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('reproduce_calibration_v05', ROOT / 'scripts/reproduce_calibration_v05.py')
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


def put_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def put_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class CalibrationReproductionV05Tests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve() / 'project'
        self.root.mkdir()
        self.manifest = {'specification': {'design_sha256': 'design', 'task_design_sha256': 'tasks',
                                         'engine_sha256': 'engine', 'runner_sha256': 'runner',
                                         'versions': {'python': 'fixture'}},
                         'design': {'name': 'fixed fixture'}}
        self.tasks = [{'run_id': 'train-c50-w020-r000', 'stage': 'train', 'candidate_id': 50,
                       'replication': 0, 'seed': 940000000, 'window': 20, 'exposure': 1.0,
                       'config_sha256': 'configuration'}]
        self.row = {**self.tasks[0], 'status': 'ok', 'error': ''}
        put_json(self.root / replay.SOURCE_REPORT,
                 {'screening': [{'runs': [{'seed': 7}]}], 'finalists': [{'runs': [{'seed': 8}]}]})

    def install_copy(self, relative, rows=None, manifest=None):
        directory = self.root / relative
        put_rows(directory / 'runs.csv', rows or [self.row])
        put_json(directory / 'manifest.json', manifest or self.manifest)
        return directory

    def test_exact_replays_are_classified_but_old_nonconflicting_inventory_retained(self):
        self.install_copy(replay.CANONICAL)
        self.install_copy('results/replay-first')
        history = self.root / 'results/history/runs.csv'
        put_rows(history, [{'run_id': 'old', 'seed': 99}])
        result = replay.classify_prior_runs(self.root, self.root / 'results/new', self.manifest, self.tasks)
        self.assertEqual(len(result['replays']), 2)
        self.assertEqual(result['historical_csvs'], [history])
        self.assertEqual(result['planned_seed_count'], 1)

    def test_direct_and_companion_stream_collisions_require_exact_rows(self):
        for bad_row in ({**self.row, 'candidate_id': 46},
                        {**self.row, 'seed': self.row['seed'] ^ 77110033}):
            with self.subTest(bad_row=bad_row):
                self.install_copy('results/incompatible', rows=[bad_row])
                with self.assertRaisesRegex(ValueError, 'coordinate'):
                    replay.classify_prior_runs(self.root, self.root / 'results/new', self.manifest, self.tasks)

    def test_unidentified_or_different_manifest_collision_is_rejected(self):
        directory = self.install_copy('results/incompatible')
        changed = copy.deepcopy(self.manifest)
        changed['specification']['engine_sha256'] = 'another engine'
        put_json(directory / 'manifest.json', changed)
        with self.assertRaisesRegex(ValueError, 'specification'):
            replay.classify_prior_runs(self.root, self.root / 'results/new', self.manifest, self.tasks)
        (directory / 'manifest.json').unlink()
        with self.assertRaisesRegex(ValueError, 'Unidentified'):
            replay.classify_prior_runs(self.root, self.root / 'results/new', self.manifest, self.tasks)

    def test_duplicate_rows_and_missing_seed_are_not_accepted(self):
        directory = self.install_copy('results/incompatible', rows=[self.row, self.row])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            replay.classify_prior_runs(self.root, self.root / 'results/new', self.manifest, self.tasks)
        invalid = dict(self.row)
        invalid.pop('seed')
        put_rows(directory / 'runs.csv', [invalid])
        with self.assertRaisesRegex(ValueError, 'Unverifiable'):
            replay.classify_prior_runs(self.root, self.root / 'results/new', self.manifest, self.tasks)

    def test_canonical_outputs_and_unrelated_existing_directory_are_protected(self):
        canonical = self.root / replay.CANONICAL
        for destination in (canonical, canonical / 'nested', canonical.parent, self.root):
            with self.subTest(destination=destination):
                with self.assertRaisesRegex(ValueError, 'separate'):
                    replay.validate_output(self.root, destination, self.manifest)
        unrelated = self.root / 'results/unrelated'
        unrelated.mkdir(parents=True)
        (unrelated / 'notes.txt').write_text('must be preserved')
        with self.assertRaisesRegex(ValueError, 'Nonempty'):
            replay.validate_output(self.root, unrelated, self.manifest)
        self.assertEqual((unrelated / 'notes.txt').read_text(), 'must be preserved')

    def test_prepare_only_delegates_to_byte_identical_isolated_sources(self):
        # A stub subprocess observes the actual staged files and arguments;
        # it writes only a manifest, never invokes the economic engine.
        input_path = Path('data/raw/fixture.csv')
        design = {'input_sha256': {str(input_path): 'placeholder'}}
        source_paths = [replay.RUNNER, replay.HELPER, replay.DESIGN, replay.PROTOCOL,
                        input_path, Path('src/volmemory/config.py')]
        for relative in source_paths:
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('fixture bytes for ' + str(relative))
        put_json(self.root / replay.CANONICAL / 'manifest.json', self.manifest)
        history = self.root / 'results/history/runs.csv'
        put_rows(history, [{'run_id': 'old', 'seed': 99}])
        destination = self.root / 'results/replay'
        staged_paths = []

        def fake_child(command, *, cwd, check):
            staged = Path(cwd)
            staged_paths.append(staged)
            self.assertNotEqual(staged, self.root)
            self.assertIn('--prepare-only', command)
            self.assertNotIn('--analyze-only', command)
            self.assertEqual(command[command.index('--out') + 1], str(destination))
            self.assertEqual(command[command.index('--workers') + 1], '6')
            self.assertFalse(check)
            self.assertEqual(Path(command[1]).read_bytes(), (self.root / replay.RUNNER).read_bytes())
            self.assertEqual((staged / 'results/history/runs.csv').read_bytes(), history.read_bytes())
            self.assertFalse((staged / replay.CANONICAL / 'runs.csv').exists())
            put_json(destination / 'manifest.json', self.manifest)
            return subprocess.CompletedProcess(command, 0)

        inventory = {'replays': [], 'historical_csvs': [history], 'planned_seed_count': 1}
        with patch.object(replay, 'validate_project', return_value=(self.manifest, design, self.tasks)), \
             patch.object(replay, 'classify_prior_runs', return_value=inventory), \
             patch.object(replay.subprocess, 'run', side_effect=fake_child) as child:
            self.assertEqual(replay.replay(self.root, destination, prepare_only=True), 0)
            child.assert_called_once()
        self.assertTrue((destination / 'manifest.json').exists())
        context = json.loads((destination / 'replay_context.json').read_text())
        self.assertTrue(context['prepare_only'])
        self.assertFalse(context['economic_simulations_requested'])
        self.assertTrue(all(not path.exists() for path in staged_paths))
        self.assertEqual((self.root / replay.RUNNER).read_text(), 'fixture bytes for ' + str(replay.RUNNER))


if __name__ == '__main__':
    unittest.main()
