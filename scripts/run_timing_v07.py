#!/usr/bin/env python3
"""Fixed v0.7 dealer-timing experiment with one donor per independent seed block.

Original AI-assisted implementation, OpenAI tools, 2026-12-09.
No earlier results are overwritten. See research/precision-protocol-v07.md.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
import platform
from pathlib import Path
import sys
import time

for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_variable] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from volmemory.config import MarketConfig
from volmemory.verification_v07 import aggregate_ledger_series, audit_aggregate_ledger

from run_mechanism_v05 import (METRICS, DIAGNOSTIC_METRICS, PATH_KEYS as LEGACY_PATH_KEYS,
                               canonical_hash, file_hash, atomic_json, path_metrics)

PATH_KEYS = (*LEGACY_PATH_KEYS, 'hedge_observed_prices', 'instantaneous_background_gamma_gain')
IDENTIFIERS = ['run_id', 'scenario', 'replication', 'seed', 'window', 'a', 'b',
               'sigma_mode', 'rho_mode', 'hedge_quote', 'hedge_impact_scale',
               'config_sha256', 'task_sha256']
COLUMNS = [*IDENTIFIERS, 'status', 'error', 'block_control_status', 'block_control_error',
           'elapsed_seconds', *METRICS, *DIAGNOSTIC_METRICS,
           'mean_instantaneous_background_gamma_gain',
           'aggregate_cash_error','aggregate_stock_error','aggregate_cash_relative_error',
           'aggregate_stock_relative_error','expected_cash_formula_relative_error',
           'sigma_floor_hits', 'engine_metric_max_abs_error', 'random_tape_sha256',
           'trajectory_file', 'trajectory_sha256']


def make_tasks(design):
    n, seed_base = design['repetitions'], design['seed_base']
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError('At least two independent integer seed blocks required')
    if isinstance(seed_base, bool) or not isinstance(seed_base, int) or seed_base < 0:
        raise ValueError('Invalid seed base')
    if design['windows'] != [10, 120]:
        raise ValueError('Timing contrast requires windows [10,120]')
    if design['planned_runs_per_block'] != 9 or design['planned_runs'] != 9*n:
        raise ValueError('Timing budget must contain nine runs per block')
    if design['factorial_axes'] != {'rho_mode': ['donor', 'own'],
                                    'hedge_quote': ['start', 'post_background']}:
        raise ValueError('Timing factorial axes changed')
    if design['donor'] != {'window': 10, 'hedge_impact_scale': 0.0, 'sigma_mode': 'own',
                           'rho_mode': 'own', 'hedge_quote': 'post_background'}:
        raise ValueError('Timing donor definition changed')
    if not design['base_config']['two_stage']:
        raise ValueError('Timing changes quote only; two-stage execution must remain enabled')
    tasks=[]
    for rep in range(n):
        coordinates=[('donor',10,-1,0.0,'own','post_background')]
        for b,rho in enumerate(design['factorial_axes']['rho_mode']):
            for quote in design['factorial_axes']['hedge_quote']:
                for window in design['windows']:
                    coordinates.append((f'timing-{quote}-rho-{rho}',window,b,1.0,rho,quote))
        for scenario,window,b,eta,rho,quote in coordinates:
            config={**design['base_config'],'window':window}
            MarketConfig.from_dict(config)
            task=dict(run_id=f't07-r{rep:04d}-{scenario}-w{window:03d}',scenario=scenario,
                      replication=rep,seed=seed_base+rep,window=window,a=1,b=b,
                      sigma_mode='own',rho_mode=rho,hedge_quote=quote,hedge_impact_scale=eta,
                      config_sha256=canonical_hash(config),config=config)
            task['task_sha256']=canonical_hash(task)
            tasks.append(task)
    seeds=set(range(seed_base,seed_base+n))
    if seeds & {s ^ 77110033 for s in seeds}:
        raise ValueError('Common and idiosyncratic RNG namespaces overlap')
    return tasks


def engine_result(task, donor):
    from volmemory.experimental_v07 import TimingIntervention, run_timing
    mode=TimingIntervention(hedge_impact=task['hedge_impact_scale'],
                            correlation_source=task['rho_mode'],hedge_quote=task['hedge_quote'])
    return run_timing(MarketConfig.from_dict(task['config']),task['seed'],mode,
                      donor_returns=None if donor is None else donor['returns'],record_series=True)


def compact_series(series):
    return {**{key:np.asarray(series[key],dtype=float).copy() for key in PATH_KEYS},
            **aggregate_ledger_series(series)}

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
    rows, donor = [], None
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
            metrics.update(audit_aggregate_ledger(path,task['config']))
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
            row.update(metrics, mean_instantaneous_background_gamma_gain=float(path['instantaneous_background_gamma_gain'][task['config']['burn_in']:].mean()), status='ok', sigma_floor_hits=result.diagnostics['sigma_floor_hits'],
                       random_tape_sha256=result.diagnostics['random_tape_sha256'],
                       engine_metric_max_abs_error=max(errors, default=0.),
                       trajectory_file=relative, trajectory_sha256=file_hash(target))
            if task['scenario'] == 'donor':
                donor = path
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
        row['elapsed_seconds'] = time.perf_counter() - started
        rows.append(row)
    control = {'status': 'failed', 'error': ''}
    try:
        tape_hashes={r.get('random_tape_sha256') for r in rows}
        if len(tape_hashes)!=1 or None in tape_hashes or any(r['status']!='ok' for r in rows):
            raise ArithmeticError('Incomplete block or random innovation tapes differ')
        control['status']='ok'
    except Exception as exc:
        control['error']=f'{type(exc).__name__}: {exc}'
    for row in rows:
        row['block_control_status']=control['status']
        row['block_control_error']=control['error']
    return {'replication': tasks[0]['replication'], 'seed': tasks[0]['seed'],
            'rows': rows, 'controls': control}


def specification(design, tasks):
    files = ['src/volmemory/market.py', 'src/volmemory/config.py',
             'src/volmemory/black_scholes.py', 'src/volmemory/metrics.py',
             'src/volmemory/experimental_v05.py', 'src/volmemory/experimental_v07.py',
             'src/volmemory/verification_v07.py']
    return {'design': design, 'design_sha256': canonical_hash(design),
            'protocol_sha256': file_hash(ROOT / 'research/precision-protocol-v07.md'),
            'engine_files_sha256': {name: file_hash(ROOT / name) for name in files},
            'runner_sha256': file_hash(__file__),
            'metric_auditor_sha256': file_hash(ROOT / 'scripts/run_mechanism_v05.py'),
            'dtype_fix_record_sha256': file_hash(ROOT / 'research/dtype-fix-v07.json'), 'task_design_sha256': canonical_hash(tasks),
            'runtime': {'python': platform.python_version(),
                        'python_implementation': platform.python_implementation(),
                        'numpy': np.__version__, 'scipy': importlib.metadata.version('scipy'),
                        'platform': platform.platform()},
            'planned_runs': len(tasks)}


def read_checkpoints(out, tasks, specification_sha256):
    planned = {task['run_id']: task for task in tasks}
    completed, rows = set(), []
    for file in sorted((out / 'blocks').glob('*.json')):
        checkpoint = json.loads(file.read_text())
        rep = checkpoint['replication']
        if rep not in {t['replication'] for t in tasks}:
            raise ValueError('Unplanned checkpoint replication')
        if checkpoint['specification_sha256'] != specification_sha256 or rep in completed:
            raise ValueError('Changed/duplicate checkpoint specification')
        expected = [t for t in tasks if t['replication'] == rep]
        recorded = checkpoint['rows']
        if len(recorded) != len(expected) or {r['run_id'] for r in recorded} != {t['run_id'] for t in expected}:
            raise ValueError('Incomplete/unplanned checkpoint block')
        for row in recorded:
            task = planned[row['run_id']]
            if any(row[key] != task[key] for key in IDENTIFIERS):
                raise ValueError('Checkpoint task coordinates mismatch')
            if row['status'] not in ('ok', 'failed'):
                raise ValueError('Unknown checkpoint row status')
            if row['status'] == 'ok' and file_hash(out / row['trajectory_file']) != row['trajectory_sha256']:
                raise ValueError('Checkpoint trajectory hash mismatch')
        completed.add(rep)
        rows.extend(recorded)
    return completed, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, default=ROOT / 'configs/timing_v07.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/timing-v07')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    design = json.loads(args.design.read_text())
    tasks = make_tasks(design)
    MarketConfig.from_dict(design['base_config']).validate(production=True)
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
                    'interpretation': 'Fixed timing sensitivity designed after v0.5.1; earlier experiments preserved.'})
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
