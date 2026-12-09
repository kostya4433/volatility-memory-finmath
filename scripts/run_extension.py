"""Fixed-budget follow-up with fresh seeds, saved paths and metric cross-checks.

Original implementation, AI-assisted with OpenAI tools, 2026-12-09.
The v0.3 model and its original results remain unchanged. This follow-up was
designed after inspecting those results; it is not the original preregistration.
Monte Carlo reporting follows Morris et al. (2019), doi:10.1002/sim.8086.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time

for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_variable] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from volmemory.config import MarketConfig
from volmemory.market import run_simulation
from volmemory.experiments import canonical_hash, file_hash, _engine_hash

METRICS = ['realized_volatility', 'hedge_turnover', 'hedge_turnover_total',
           'unit_hedge_turnover', 'tail_q99', 'tail_expected_shortfall_99',
           'max_drawdown', 'excess_kurtosis', 'abs_acf_1_5', 'return_acf_1']
COLUMNS = ['run_id', 'block', 'scenario', 'replication', 'seed', 'window', 'exposure',
           'status', 'error', 'config_sha256', 'elapsed_seconds', *METRICS,
           'sigma_floor_hits', 'metric_audit_max_abs_error', 'return_path_max_abs_error',
           'trajectory_file', 'trajectory_sha256']


def make_tasks(design: dict) -> list[dict]:
    tasks = []
    for group in design['groups']:
        for rep in range(group['repetitions']):
            for setting in group['configurations']:
                cfg = {**design['base_config'], **group['overrides'], **setting}
                MarketConfig.from_dict(cfg).validate(production=True)
                run_id = f"{group['block']}-{group['scenario']}-e{setting['exposure']:.2f}-w{setting['window']:03d}-r{rep:04d}"
                tasks.append(dict(run_id=run_id, block=group['block'], scenario=group['scenario'],
                                  replication=rep, seed=group['seed_base'] + rep,
                                  window=setting['window'], exposure=setting['exposure'],
                                  config=cfg, config_sha256=canonical_hash(cfg)))
    if len({t['run_id'] for t in tasks}) != len(tasks):
        raise ValueError('Duplicate planned run identifiers')
    seeds = {t['seed'] for t in tasks}
    if seeds & {s ^ 77110033 for s in seeds}:
        raise ValueError('Common and idiosyncratic RNG namespaces overlap')
    return tasks


def independent_path_metrics(path: dict, cfg: dict) -> dict:
    """Recalculate from saved arrays without importing production metrics.

    Kurtosis is the unbiased Fisher estimator, ACF uses the full-sample mean.
    Price-derived and engine-return equality is checked separately.
    """
    r = np.asarray(path['log_returns'], float)
    n = len(r)
    z = r - math.fsum(r) / n
    square_sum = float(z @ z)
    def acf(values, lag):
        centered = values - math.fsum(values) / len(values)
        return float(centered[:-lag] @ centered[lag:] / (centered @ centered))
    g2 = n * float((z ** 4).sum()) / square_sum ** 2 - 3
    kurtosis = (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * g2 + 6)
    quantity = cfg['n_hedgers'] * cfg['contract_size'] * cfg['exposure']
    nominal = quantity * cfg['initial_price']
    absolute = np.abs(r)
    quantile = float(np.quantile(absolute, .99))
    prices = np.asarray(path['prices'], float)
    return {
        'realized_volatility': math.sqrt(square_sum / (n - 1) * cfg['annualization']),
        'hedge_turnover': float(np.sum(path['rebalance_dollars']) / (n * nominal)) if nominal else 0.,
        'hedge_turnover_total': float(np.sum(path['total_dollars']) / (n * nominal)) if nominal else 0.,
        'unit_hedge_turnover': float(np.mean(path['rebalance_units']) / quantity) if quantity else 0.,
        'tail_q99': quantile,
        'tail_expected_shortfall_99': float(absolute[absolute >= quantile].mean()),
        'max_drawdown': float(np.max(1 - prices / np.maximum.accumulate(prices))),
        'excess_kurtosis': kurtosis,
        'abs_acf_1_5': float(np.mean([acf(absolute, lag) for lag in range(1, 6)])),
        'return_acf_1': acf(r, 1),
    }


def execute_task(payload):
    task, out_string = payload
    out = Path(out_string)
    row = {key: value for key, value in task.items() if key != 'config'}
    row.update(status='failed', error='', trajectory_file='', trajectory_sha256='')
    started = time.perf_counter()
    try:
        cfg = MarketConfig.from_dict(task['config'])
        result = run_simulation(cfg, task['seed'], record_series=True)
        series, start = result.series, cfg.burn_in
        absolute_orders = np.abs(series['hedge_orders'][start:])
        ordinary_units = np.where(series['option_events'][start:], 0., absolute_orders).sum(axis=1)
        path = {
            'log_returns': series['returns'][start:], 'prices': series['prices'][start:],
            'rebalance_dollars': ordinary_units * series['hedge_execution_prices'][start:],
            'total_dollars': absolute_orders.sum(axis=1) * series['hedge_execution_prices'][start:],
            'rebalance_units': ordinary_units,
        }
        independent = independent_path_metrics(path, task['config'])
        errors = [abs(independent[k] - result.metrics[k]) for k in result.metrics]
        if not all(math.isfinite(v) for v in independent.values()):
            raise ArithmeticError('Nonfinite independently calculated metric')
        for key in result.metrics:
            if not np.isclose(independent[key], result.metrics[key], rtol=2e-10, atol=2e-12):
                raise ArithmeticError(f'Metric cross-check failed: {key}')
        price_error = float(np.max(np.abs(np.diff(np.log(path['prices'])) - path['log_returns'])))
        if price_error > 2e-12:
            raise ArithmeticError('Recorded returns disagree with price path')
        relative = f"paths/{task['run_id']}.npz"
        target = out / relative
        temporary = target.with_suffix('.tmp')
        with temporary.open('wb') as handle:
            np.savez_compressed(handle, **path)
        os.replace(temporary, target)
        row.update(independent, status='ok', sigma_floor_hits=result.diagnostics['sigma_floor_hits'],
                   metric_audit_max_abs_error=max(errors), return_path_max_abs_error=price_error,
                   trajectory_file=relative, trajectory_sha256=file_hash(target))
    except Exception as exc:
        # An unsuccessful seed stays in the dataset and is never replaced.
        row['error'] = f'{type(exc).__name__}: {exc}'
    row['elapsed_seconds'] = time.perf_counter() - started
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, default=ROOT / 'configs/extension_design.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/extension-v04')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    design = json.loads(args.design.read_text())
    tasks = make_tasks(design)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'paths').mkdir(exist_ok=True)
    specification = {'design': design, 'design_sha256': file_hash(args.design),
                     'protocol_sha256': file_hash(ROOT / 'research/extension-protocol-v04.md'),
                     'engine_sha256': _engine_hash(), 'runner_sha256': file_hash(__file__),
                     'task_design_sha256': canonical_hash({'tasks': tasks}), 'planned_runs': len(tasks)}
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())['specification'] != specification:
            raise ValueError('Output belongs to a different locked extension; no overwrite allowed')
    else:
        manifest_path.write_text(json.dumps({'specification': specification,
                'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'interpretation': 'Follow-up designed after v0.3 results; independent simulation seeds, same model.'},
                indent=2, ensure_ascii=False) + '\n')
    if args.prepare_only:
        print(f'Locked {len(tasks)} runs in {manifest_path}', flush=True)
        return
    csv_path = out / 'runs.csv'
    planned = {t['run_id']: t for t in tasks}
    existing = {}
    if csv_path.exists():
        with csv_path.open(newline='') as handle:
            for row in csv.DictReader(handle):
                key = row['run_id']
                if key not in planned or key in existing or row['status'] not in ('ok', 'failed'):
                    raise ValueError('Damaged, duplicate or unplanned saved result')
                expected = planned[key]
                for field in ('block', 'scenario', 'config_sha256'):
                    if row[field] != str(expected[field]):
                        raise ValueError(f'Saved row disagrees with specification: {key}/{field}')
                for field in ('seed', 'replication', 'window', 'exposure'):
                    if float(row[field]) != expected[field]:
                        raise ValueError(f'Saved design coordinate mismatch: {key}/{field}')
                if row['status'] == 'ok' and file_hash(out / row['trajectory_file']) != row['trajectory_sha256']:
                    raise ValueError(f'Saved trajectory hash mismatch: {key}')
                existing[key] = row
    pending = [(t, str(out)) for t in tasks if t['run_id'] not in existing]
    print(f'{len(existing)} recorded, {len(pending)} pending; fixed budget {len(tasks)}', flush=True)
    with csv_path.open('a' if existing else 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if not existing:
            writer.writeheader()
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            for count, row in enumerate(pool.map(execute_task, pending, chunksize=4), len(existing) + 1):
                writer.writerow(row)
                handle.flush()
                if count % 25 == 0:
                    os.fsync(handle.fileno())
                if count % 100 == 0 or count == len(tasks):
                    print(f'{count}/{len(tasks)} recorded; latest status {row["status"]}', flush=True)
    print('Fixed experiment completed. Failed rows, if any, have been retained.', flush=True)


if __name__ == '__main__':
    main()
