#!/usr/bin/env python3
"""Replay the frozen v0.5 calibration in a new output directory.

The original runner rejects any old seed collision, including its own exact
reproduction. This wrapper keeps its bytes unchanged. It first checks sources,
inputs, tasks and every previous RNG namespace, allowing collisions only for
manifest-bound copies of this exact experiment. It then executes the frozen
runner in a temporary minimal project copy, with historical non-replay CSVs
visible and exact replays excluded from that historical-seed inventory.

No monkeypatch, seed replacement, new search or changed economic specification.
--prepare-only verifies the complete plumbing without any economic simulation.
AI-assisted implementation, OpenAI tools.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = Path('results/calibration-ensemble-v05')
DESIGN = Path('configs/calibration_ensemble_v05.json')
PROTOCOL = Path('research/calibration-protocol-v05.md')
RUNNER = Path('scripts/calibration_ensemble_v05.py')
HELPER = Path('scripts/run_extension.py')
SOURCE_REPORT = Path('results/calibration-v03/calibration_report.json')
COORDINATES = ('candidate_id', 'replication', 'seed', 'window', 'exposure')


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read_rows(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def namespace(seeds):
    return set(seeds) | {seed ^ 77110033 for seed in seeds}


def experiment_specification(manifest):
    # Runtime versions are retained in each output but do not change the named
    # simulation design. The frozen runner still requires identical versions
    # when resuming an existing output; this wrapper does not weaken that gate.
    return {key: value for key, value in manifest['specification'].items() if key != 'versions'}


def require_same_experiment(manifest, canonical):
    if experiment_specification(manifest) != experiment_specification(canonical):
        raise ValueError('Replay manifest differs from the frozen experiment specification')
    if manifest.get('design') != canonical.get('design'):
        raise ValueError('Replay manifest design differs from the frozen experiment')


def verify_replay_rows(rows, tasks):
    expected = {task['run_id']: task for task in tasks}
    seen = set()
    for row in rows:
        run_id = row.get('run_id')
        if run_id not in expected or run_id in seen:
            raise ValueError('Replay has an unplanned or duplicate run identifier')
        seen.add(run_id)
        task = expected[run_id]
        for key in ('stage', 'config_sha256'):
            if row.get(key) != str(task[key]):
                raise ValueError('Replay row differs in ' + key)
        for key in COORDINATES:
            try:
                matches = float(row[key]) == task[key]
            except (KeyError, TypeError, ValueError):
                matches = False
            if not matches:
                raise ValueError('Replay row differs in coordinate ' + key)
    # Partial rows and failed rows remain valid provenance for resumption;
    # the frozen runner separately retains failures and checks saved paths.


def validate_project(root):
    root = Path(root).resolve()
    manifest = read_json(root / CANONICAL / 'manifest.json')
    design = read_json(root / DESIGN)
    spec = manifest['specification']
    expected = {'design_sha256': sha256(root / DESIGN), 'protocol_sha256': sha256(root / PROTOCOL),
                'runner_sha256': sha256(root / RUNNER), 'metric_auditor_sha256': sha256(root / HELPER)}
    core_hash = canonical_hash({name: sha256(root / 'src/volmemory' / name)
                               for name in ('config.py', 'market.py', 'black_scholes.py', 'metrics.py')})
    expected['engine_sha256'] = core_hash
    if any(spec.get(key) != value for key, value in expected.items()):
        raise ValueError('Frozen source, design or protocol hash differs from canonical manifest')
    if manifest['design'] != design or spec['input_sha256'] != design['input_sha256']:
        raise ValueError('Canonical design/input bindings differ')
    for relative, digest in design['input_sha256'].items():
        path = root / relative
        if not path.is_file() or sha256(path) != digest:
            raise ValueError('Missing or changed frozen input: ' + relative)
    # Import only after hash checks; make_tasks validates the frozen coordinates
    # and makes no economic runs. The subprocess later imports its staged copy.
    module_spec = importlib.util.spec_from_file_location('_frozen_v05_replay_contract', root / RUNNER)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    tasks = module.make_tasks(design)
    if canonical_hash({'tasks': tasks}) != spec['task_design_sha256'] or len(tasks) != spec['planned_runs']:
        raise ValueError('Frozen task hash or budget differs')
    canonical_rows = read_rows(root / CANONICAL / 'runs.csv')
    verify_replay_rows(canonical_rows, tasks)
    if len(canonical_rows) != len(tasks):
        raise ValueError('Canonical reference is not a complete recorded design')
    return manifest, design, tasks


def validate_output(root, output, canonical_manifest):
    canonical = (Path(root) / CANONICAL).resolve()
    output = Path(output).resolve()
    if output == canonical or canonical in output.parents or output in canonical.parents:
        raise ValueError('Output must be separate from the canonical result directory and its ancestors')
    if output.exists() and not output.is_dir():
        raise ValueError('Output is not a directory')
    if output.is_dir() and any(output.iterdir()):
        manifest_path = output / 'manifest.json'
        if not manifest_path.is_file():
            raise ValueError('Nonempty output directory has no compatible replay manifest')
        require_same_experiment(read_json(manifest_path), canonical_manifest)
    return output


def classify_prior_runs(root, output, canonical_manifest, tasks):
    """Reject every conflicting namespace unless the whole CSV is a replay."""
    root = Path(root).resolve()
    new_seeds = {task['seed'] for task in tasks}
    wanted = namespace(new_seeds)
    if len(wanted) != 2 * len(new_seeds):
        raise ValueError('New idiosyncratic/common RNG streams collide')
    prior = read_json(root / SOURCE_REPORT)
    original_seeds = {int(run['seed']) for group in ('screening', 'finalists')
                      for candidate in prior[group] for run in candidate['runs']}
    if wanted & namespace(original_seeds):
        raise ValueError('Replay seeds collide with original calibration namespaces')
    paths = sorted((root / 'results').glob('**/runs.csv'))
    output_csv = Path(output) / 'runs.csv'
    if output_csv.is_file() and output_csv.resolve() not in {p.resolve() for p in paths}:
        paths.append(output_csv)
    replay, historical = [], []
    for path in paths:
        rows = read_rows(path)
        try:
            seeds = {int(row['seed']) for row in rows}
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError('Unverifiable historical seed: ' + str(path)) from error
        if wanted & namespace(seeds):
            manifest_path = path.parent / 'manifest.json'
            if not manifest_path.is_file():
                raise ValueError('Unidentified historical RNG collision: ' + str(path))
            require_same_experiment(read_json(manifest_path), canonical_manifest)
            verify_replay_rows(rows, tasks)
            replay.append({'path': str(path), 'rows': len(rows), 'runs_sha256': sha256(path),
                           'manifest_sha256': sha256(manifest_path)})
        else:
            historical.append(path)
    return {'replays': replay, 'historical_csvs': historical,
            'original_calibration_seed_count': len(original_seeds), 'planned_seed_count': len(new_seeds)}


def make_staging(root, staging, design, historical_csvs):
    """Copy only required bytes; no symlink-resolved ROOT or mutation of inputs."""
    root, staging = Path(root).resolve(), Path(staging).resolve()
    relatives = {DESIGN, PROTOCOL, RUNNER, HELPER, *map(Path, design['input_sha256'])}
    relatives.update(path.relative_to(root) for path in (root / 'src/volmemory').glob('*.py'))
    for path in historical_csvs:
        # A non-replay output outside root would have no conflicting seeds and
        # is normally empty. Give any such CSV an explicit isolated inventory
        # name so the original runner still checks it.
        path = Path(path).resolve()
        if path.is_relative_to(root):
            relatives.add(path.relative_to(root))
        else:
            destination = staging / 'results/external-seed-inventory' / sha256(path) / 'runs.csv'
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
    copied = {}
    for relative in sorted(relatives):
        source, destination = root / relative, staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        digest = sha256(source)
        if sha256(destination) != digest:
            raise ValueError('Staged byte mismatch: ' + str(relative))
        copied[str(relative)] = digest
    return copied


def replay(root, output, *, prepare_only=False, analyze_only=False):
    if prepare_only and analyze_only:
        raise ValueError('Choose prepare-only or analyze-only, not both')
    root = Path(root).resolve()
    manifest, design, tasks = validate_project(root)
    output = validate_output(root, output, manifest)
    inventory = classify_prior_runs(root, output, manifest, tasks)
    with tempfile.TemporaryDirectory(prefix='volmemory-calibration-v05-replay-') as temporary:
        staged = Path(temporary)
        copied = make_staging(root, staged, design, inventory['historical_csvs'])
        command = [sys.executable, str(staged / RUNNER), '--design', str(staged / DESIGN),
                   '--out', str(output), '--workers', '6']
        if prepare_only:
            command.append('--prepare-only')
        if analyze_only:
            command.append('--analyze-only')
        print(f'Verified {len(inventory["replays"])} copies of the same experiment; '
              f'{len(inventory["historical_csvs"])} non-replay CSVs remain in the seed audit.', flush=True)
        completed = subprocess.run(command, cwd=staged, check=False)
        if completed.returncode != 0:
            return completed.returncode
        require_same_experiment(read_json(output / 'manifest.json'), manifest)
        context = {'schema_version': 1, 'kind': 'exact-design-replay-not-new-independent-samples',
                   'prepare_only': bool(prepare_only), 'analyze_only': bool(analyze_only),
                   'economic_simulations_requested': not (prepare_only or analyze_only),
                   'canonical_manifest_sha256': sha256(root / CANONICAL / 'manifest.json'),
                   'wrapper_sha256': sha256(__file__), 'copied_files_sha256': copied,
                   'classified_replays': inventory['replays'],
                   'historical_seed_inventory': [str(p) for p in inventory['historical_csvs']],
                   'planned_seed_count': inventory['planned_seed_count'],
                   'scope': 'Only exact manifest/task-bound copies are exempted from prior-seed collision checks. Sources, inputs, RNG seeds and frozen runner remain unchanged. Runtime versions stay in the output manifest; bitwise equality across runtimes is not promised.'}
        (output / 'replay_context.json').write_text(json.dumps(context, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--analyze-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        return replay(args.project, args.out, prepare_only=args.prepare_only, analyze_only=args.analyze_only)
    except (ValueError, OSError, KeyError) as error:
        print('Replay blocked: ' + str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
