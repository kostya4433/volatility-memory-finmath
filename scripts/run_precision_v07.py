#!/usr/bin/env python3
"""Fixed v0.7 precision experiment: 800 new independent 12-branch blocks.

Uses the preserved v0.5 model and task semantics, with the disclosed strike
array dtype correction. Earlier result directories are never modified.
AI-assisted implementation, OpenAI tools. See research/precision-protocol-v07.md.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_variable] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from volmemory.config import MarketConfig
from volmemory.verification_v07 import aggregate_ledger_series, audit_aggregate_ledger, LEDGER_KEYS
from volmemory.provenance import historical_source_provenance
import run_mechanism_v05 as legacy
from run_mechanism_v05 import (METRICS, DIAGNOSTIC_METRICS, IDENTIFIERS, PATH_KEYS,
    canonical_hash, file_hash, atomic_json, path_metrics, engine_result)

LEDGER_METRICS = ['aggregate_cash_error', 'aggregate_stock_error',
    'aggregate_cash_relative_error', 'aggregate_stock_relative_error',
    'expected_cash_formula_relative_error']
COLUMNS = legacy.COLUMNS + LEDGER_METRICS
PROTOCOL_COMMIT = '10c1961347e489685887ab366d684734925e61a2'


def run_id(rep, scenario, window):
    return f'p07-r{rep:04d}-{scenario}-w{window:03d}'


def make_tasks(design):
    tasks = legacy.make_tasks(design)
    for task in tasks:
        task['run_id'] = run_id(task['replication'], task['scenario'], task['window'])
        task.pop('task_sha256')
        task['task_sha256'] = canonical_hash(task)
    return tasks


def validate_production_design(design):
    old = json.loads((ROOT / 'configs/mechanism_v05.json').read_text())
    if design['base_config'] != old['base_config']:
        raise ValueError('The preregistered baseline configuration changed')
    expected = {'version':'v0.7-precision', 'repetitions':800, 'seed_base':7100000000,
                'planned_runs':9600, 'planned_runs_per_block':12, 'windows':[10,120]}
    for key, value in expected.items():
        if design.get(key) != value:
            raise ValueError('Production protocol coordinate changed: '+key)
    bs = design['bootstrap']
    for key, value in {'repetitions':50000, 'seed':7100990001, 'confidence':.95,
                       'family':['S0','S1','R0','R1','I'], 'bit_generator':'PCG64',
                       'quantile_method':'higher'}.items():
        if bs.get(key) != value:
            raise ValueError('Production bootstrap coordinate changed: '+key)
    if design.get('contrasts') != {'S0':'D10-D00','S1':'D11-D01','R0':'D01-D00',
                                    'R1':'D11-D10','I':'D11-D10-D01+D00'}:
        raise ValueError('Registered contrasts changed')
    MarketConfig.from_dict(design['base_config']).validate(production=True)
    make_tasks(design)


def verify_namespace_separation(design):
    current=set(range(design['seed_base'],design['seed_base']+design['repetitions']))
    timing=set(range(7200000000,7200000400))
    previous=set()
    for name in ('final','extension-v04','mechanism-v05','calibration-ensemble-v05'):
        with (ROOT / 'results' / name / 'runs.csv').open(newline='') as handle:
            previous.update(int(row['seed']) for row in csv.DictReader(handle))
    streams=lambda x: x | {seed ^ 77110033 for seed in x}
    if streams(current)&streams(timing) or streams(current)&streams(previous):
        raise ValueError('New random-number namespace overlaps a previous or timing stream')
    return {'old_unique_seeds':len(previous),'new_unique_seeds':len(current),
            'timing_unique_seeds':len(timing),'disjoint_primary_xor_timing_old':True,
            'scope':'Distinct RNG initialization namespaces, not a proof of mathematical stream independence.'}


def compact_series(series):
    return {**legacy.compact_series(series), **aggregate_ledger_series(series)}


def read_checkpoints(out, tasks, specification_sha256):
    completed, rows = legacy.read_checkpoints(out, tasks, specification_sha256)
    for row in rows:
        if row['status'] == 'ok' and row['trajectory_file'] != f'paths/{row["run_id"]}.npz':
            raise ValueError('Checkpoint path does not match its planned run identifier')
    return completed, rows

def atomic_csv(path, rows):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row['run_id']))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def execute_block(payload):
    tasks, out_string = payload
    out = Path(out_string)
    (out / 'paths').mkdir(parents=True, exist_ok=True)
    rows, retained, donor = [], {}, None
    for task in tasks:
        row = {key: task[key] for key in IDENTIFIERS}
        row.update(status='failed', error='', trajectory_file='', trajectory_sha256='',
                   block_control_status='pending', block_control_error='')
        started = time.perf_counter()
        try:
            if ('donor' in (task['sigma_mode'], task['rho_mode'])) and donor is None:
                raise RuntimeError('Required common donor failed; no replacement donor')
            result = engine_result(task, donor)
            path = compact_series(result.series)
            metrics = path_metrics(path, task['config'], task['hedge_impact_scale'])
            metrics.update(audit_aggregate_ledger(path, task['config']))
            errors = []
            for name in METRICS:
                if name in result.metrics:
                    error = abs(metrics[name] - result.metrics[name])
                    errors.append(error)
                    if not np.isclose(metrics[name], result.metrics[name], rtol=2e-10, atol=2e-12):
                        raise ArithmeticError('Engine/independent metric mismatch: ' + name)
            relative = f'paths/{task["run_id"]}.npz'
            target = out / relative
            temporary = target.with_suffix('.tmp')
            with temporary.open('wb') as handle:
                np.savez_compressed(handle, **path)
            os.replace(temporary, target)
            row.update(metrics, status='ok', sigma_floor_hits=result.diagnostics['sigma_floor_hits'],
                       random_tape_sha256=result.diagnostics['random_tape_sha256'],
                       engine_metric_max_abs_error=max(errors, default=0.),
                       trajectory_file=relative, trajectory_sha256=file_hash(target))
            if task['scenario'] == 'donor':
                donor = path
            if task['scenario'] in ('donor', 'zero_impact', 'fixed_sigma'):
                retained[(task['scenario'], task['window'])] = path
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
        row['elapsed_seconds'] = time.perf_counter() - started
        rows.append(row)
    control = {'status': 'failed', 'error': '', 'zero_impact_price_error': 0.,
               'fixed_sigma_price_error': 0., 'fixed_sigma_holdings_error': 0.}
    try:
        tape_hashes = {r.get('random_tape_sha256') for r in rows}
        if len(tape_hashes) != 1 or None in tape_hashes:
            raise ArithmeticError('Random innovation tapes differ or are missing within seed block')
        donor_path = retained[('donor', 10)]
        zero_path = retained[('zero_impact', 120)]
        f10, f120 = retained[('fixed_sigma', 10)], retained[('fixed_sigma', 120)]
        control['zero_impact_price_error'] = float(np.max(np.abs(np.log(donor_path['prices']) - np.log(zero_path['prices']))))
        control['fixed_sigma_price_error'] = float(np.max(np.abs(np.log(f10['prices']) - np.log(f120['prices']))))
        control['fixed_sigma_holdings_error'] = float(np.max(np.abs(f10['dealer_holdings'] - f120['dealer_holdings'])))
        if max(control[k] for k in ('zero_impact_price_error', 'fixed_sigma_price_error', 'fixed_sigma_holdings_error')) > 2e-12:
            raise ArithmeticError('A negative control failed')
        control['status'] = 'ok'
    except Exception as exc:
        control['error'] = f'{type(exc).__name__}: {exc}'
    for row in rows:
        row['block_control_status'] = control['status']
        row['block_control_error'] = control['error']
        for name in ('zero_impact_price_error', 'fixed_sigma_price_error', 'fixed_sigma_holdings_error'):
            row[name] = control[name]
    return {'replication': tasks[0]['replication'], 'seed': tasks[0]['seed'],
            'rows': rows, 'controls': control}


def specification(design, tasks):
    protocol = ROOT / 'research/precision-protocol-v07.md'
    committed = subprocess.check_output(['git','show',PROTOCOL_COMMIT+':research/precision-protocol-v07.md'],cwd=ROOT)
    import hashlib
    if hashlib.sha256(committed).hexdigest() != file_hash(protocol):
        raise ValueError('Current protocol differs from its fixed pre-run commit')
    fix = json.loads((ROOT / 'research/dtype-fix-v07.json').read_text())
    if not fix.get('float_baseline_bitwise_verified'):
        raise ValueError('The float-baseline dtype compatibility record has not passed')
    for name, item in fix['sources'].items():
        if file_hash(ROOT/name) != item['after_sha256'] or file_hash(ROOT/item['archived_file']) != item['before_sha256']:
            raise ValueError('Dtype correction evidence has stale source hashes: '+name)
        historical_source_provenance(ROOT, name)
    files = ['src/volmemory/market.py','src/volmemory/config.py',
             'src/volmemory/black_scholes.py','src/volmemory/metrics.py',
             'src/volmemory/experimental_v05.py','src/volmemory/verification_v07.py',
             'src/volmemory/provenance.py']
    return {'design':design,'design_sha256':canonical_hash(design),
            'protocol_sha256':file_hash(protocol),'protocol_commit':PROTOCOL_COMMIT,
            'implementation_commit':subprocess.check_output(
                ['git','log','-1','--format=%H','--',*files,'scripts/run_precision_v07.py',
                 'scripts/run_mechanism_v05.py','configs/precision_v07.json'],
                cwd=ROOT,text=True).strip(),
            'engine_files_sha256':{name:file_hash(ROOT/name) for name in files},
            'runner_sha256':file_hash(__file__),
            'adapter_dependency_sha256':file_hash(ROOT/'scripts/run_mechanism_v05.py'),
            'dtype_fix_record_sha256':file_hash(ROOT/'research/dtype-fix-v07.json'),
            'rng_namespace_audit':verify_namespace_separation(design),
            'task_design_sha256':canonical_hash(tasks),'planned_runs':len(tasks),
            'runtime':{'python':platform.python_version(),'python_implementation':platform.python_implementation(),
                       'numpy':np.__version__,'scipy':importlib.metadata.version('scipy'),'platform':platform.platform()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, default=ROOT / 'configs/precision_v07.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/precision-v07')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    design = json.loads(args.design.read_text())
    tasks = make_tasks(design)
    validate_production_design(design)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'blocks').mkdir(exist_ok=True)
    (out / 'paths').mkdir(exist_ok=True)
    spec = specification(design, tasks)
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())['specification'] != spec:
            raise ValueError('Output belongs to a different locked specification; no overwrite')
    else:
        atomic_json(manifest_path, {'specification': spec,
                    'created_at_utc': datetime.now(timezone.utc).isoformat(),
                    'interpretation': 'Fixed precision follow-up designed after v0.5.1; 800 new blocks, no old/new pooling.'})
    if args.prepare_only:
        print(f'Prepared {len(tasks)} runs; no simulations executed', flush=True)
        return
    spec_hash = canonical_hash(spec)
    completed, rows = read_checkpoints(out, tasks, spec_hash)
    atomic_csv(out / 'runs.csv', rows)
    pending = [[t for t in tasks if t['replication'] == rep]
               for rep in range(design['repetitions']) if rep not in completed]
    print(f'{len(completed)}/{design["repetitions"]} blocks recorded; {len(pending)} pending', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {pool.submit(execute_block, (block, str(out))): block for block in pending}
        for future in as_completed(futures):
            block = future.result()
            block['specification_sha256'] = spec_hash
            atomic_json(out / 'blocks' / f'r{block["replication"]:04d}.json', block)
            rows.extend(block['rows'])
            atomic_csv(out / 'runs.csv', rows)
            completed.add(block['replication'])
            failed = sum(row['status'] != 'ok' for row in rows)
            print(f'{len(completed)}/{design["repetitions"]} blocks; {len(rows)}/{len(tasks)} rows; {failed} failed', flush=True)
    print('Fixed-budget run completed; all failures retained.', flush=True)


if __name__ == '__main__':
    main()
