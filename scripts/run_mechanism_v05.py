#!/usr/bin/env python3
"""Fixed v0.5 mechanism experiment with one donor per independent seed block.

Original AI-assisted implementation, OpenAI tools, 2026-12-09.
No v0.3/v0.4 files are overwritten. See the frozen mechanism protocol.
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

METRICS = ['realized_volatility', 'hedge_turnover', 'hedge_turnover_total',
           'unit_hedge_turnover', 'tail_q99', 'tail_expected_shortfall_99',
           'max_drawdown', 'excess_kurtosis', 'abs_acf_1_5', 'return_acf_1']
DIAGNOSTIC_METRICS = ['mean_input_sigma', 'sd_input_sigma', 'mean_inverse_sigma',
                      'mean_noise_correlation', 'sd_noise_correlation',
                      'mean_gamma_gain', 'rms_gamma_gain', 'mean_potential_gamma_gain',
                      'rms_potential_gamma_gain', 'mean_aggregate_vanna',
                      'rms_aggregate_vanna', 'positive_aggregate_vanna_fraction',
                      'mean_d2_positive_fraction',
                      'annual_base_variance', 'annual_hedge_variance',
                      'annual_twice_covariance', 'variance_identity_error',
                      'price_return_identity_error', 'stage_return_identity_error',
                      'hedge_inventory_identity_error', 'telescoping_error',
                      'hedge_cumulative_return', 'hedge_inventory_change_return',
                      'min_dealer_holdings', 'max_dealer_holdings']
IDENTIFIERS = ['run_id', 'scenario', 'replication', 'seed', 'window', 'a', 'b',
               'sigma_mode', 'rho_mode', 'hedge_impact_scale', 'config_sha256', 'task_sha256']
COLUMNS = [*IDENTIFIERS, 'status', 'error', 'block_control_status', 'block_control_error',
           'zero_impact_price_error', 'fixed_sigma_price_error', 'fixed_sigma_holdings_error',
           'elapsed_seconds', *METRICS, *DIAGNOSTIC_METRICS,
           'sigma_floor_hits', 'engine_metric_max_abs_error', 'random_tape_sha256',
           'trajectory_file', 'trajectory_sha256']
PATH_KEYS = ('prices', 'returns', 'base_returns', 'hedge_returns', 'dealer_holdings',
             'estimated_volatility', 'noise_correlations', 'rebalance_units',
             'rebalance_dollars', 'total_units', 'total_dollars', 'gamma_gain',
             'potential_gamma_gain', 'aggregate_vanna', 'd2_positive_fraction')


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run_id(rep, scenario, window):
    return f'm05-r{rep:04d}-{scenario}-w{window:03d}'


def make_tasks(design):
    n, seed_base = design['repetitions'], design['seed_base']
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError('At least two independent integer seed blocks required')
    if isinstance(seed_base, bool) or not isinstance(seed_base, int) or seed_base < 0:
        raise ValueError('Invalid seed base')
    if design['windows'] != [10, 120]:
        raise ValueError('Frozen window contrast requires [10,120] in this order')
    if design['planned_runs_per_block'] != 12 or design['planned_runs'] != 12 * n:
        raise ValueError('Planned budget must contain twelve runs per seed block')
    if design['factorial_axes'] != {'sigma_mode': ['donor', 'own'], 'rho_mode': ['donor', 'own']}:
        raise ValueError('Factorial axis definition changed')
    expected_controls = [('zero_impact', 120, 0., 'own', 'own'),
                         ('fixed_sigma', 10, 1., 'fixed', 'own'),
                         ('fixed_sigma', 120, 1., 'fixed', 'own')]
    controls = [(x['name'], x['window'], x['hedge_impact_scale'], x['sigma_mode'], x['rho_mode'])
                for x in design['controls']]
    if controls != expected_controls or design['donor'] != {
        'window': 10, 'hedge_impact_scale': 0., 'sigma_mode': 'own', 'rho_mode': 'own'}:
        raise ValueError('Donor/control definition changed')
    tasks = []
    for rep in range(n):
        points = [('donor', 10, -1, -1, 0., 'own', 'own')]
        for a in (0, 1):
            for b in (0, 1):
                for w in design['windows']:
                    points.append((f'factorial-a{a}b{b}', w, a, b, 1.,
                                   'own' if a else 'donor', 'own' if b else 'donor'))
        points.extend((name, w, -1, -1, eta, sigma, rho)
                      for name, w, eta, sigma, rho in controls)
        for scenario, window, a, b, eta, sigma, rho in points:
            config = {**design['base_config'], 'window': window}
            MarketConfig.from_dict(config)
            task = dict(run_id=run_id(rep, scenario, window), scenario=scenario,
                        replication=rep, seed=seed_base + rep, window=window, a=a, b=b,
                        sigma_mode=sigma, rho_mode=rho, hedge_impact_scale=eta,
                        config_sha256=canonical_hash(config), config=config)
            task['task_sha256'] = canonical_hash(task)
            tasks.append(task)
    seeds = set(range(seed_base, seed_base + n))
    if seeds & {s ^ 77110033 for s in seeds}:
        raise ValueError('Independent common and idiosyncratic RNG namespaces overlap')
    return tasks


def path_metrics(path, cfg, hedge_impact_scale):
    """Independent array-level metrics and exact accounting identities."""
    arrays = {key: np.asarray(path[key], dtype=float) for key in PATH_KEYS}
    steps, start = cfg['steps'], cfg['burn_in']
    for key, value in arrays.items():
        length = steps + 1 if key in ('prices', 'dealer_holdings') else steps
        if value.shape != (length,) or not np.isfinite(value).all():
            raise ValueError(f'Bad shape or nonfinite compact path: {key}')
    if (arrays['prices'] <= 0).any() or (arrays['estimated_volatility'] <= 0).any():
        raise ValueError('Positive prices and input sigma required')
    if ((arrays['noise_correlations'] < 0) | (arrays['noise_correlations'] > 1)).any():
        raise ValueError('Noise correlations outside [0,1]')
    for key in ('rebalance_units', 'rebalance_dollars', 'total_units', 'total_dollars'):
        if (arrays[key] < 0).any():
            raise ValueError('Negative absolute turnover')
    for ordinary, total in (('rebalance_units', 'total_units'), ('rebalance_dollars', 'total_dollars')):
        if (arrays[ordinary] > arrays[total] + 1e-12).any():
            raise ValueError('Rebalance turnover exceeds total turnover')
    if ((arrays['d2_positive_fraction'] < 0) | (arrays['d2_positive_fraction'] > 1)).any():
        raise ValueError('Invalid d2-positive contract fraction')
    full_r = arrays['returns']
    holdings = arrays['dealer_holdings']
    quantity = cfg['n_hedgers'] * cfg['contract_size'] * cfg['exposure']
    impact = hedge_impact_scale * cfg['price_impact']
    price_error = float(np.max(np.abs(np.diff(np.log(arrays['prices'])) - full_r)))
    stage_error = float(np.max(np.abs(full_r - arrays['base_returns'] - arrays['hedge_returns'])))
    inventory_error = float(np.max(np.abs(arrays['hedge_returns'] - impact * np.diff(holdings))))
    if max(price_error, stage_error, inventory_error) > 2e-12:
        raise ArithmeticError('Price/stage/inventory path identity failed')
    if holdings.min() < -1e-10 or holdings.max() > quantity + 1e-10:
        raise ArithmeticError('Short-call hedge inventory outside [0,Nq]')
    r = full_r[start:]
    base, hedge = arrays['base_returns'][start:], arrays['hedge_returns'][start:]
    n = len(r)
    centered = r - math.fsum(r) / n
    square_sum = float(centered @ centered)
    if n < 7 or square_sum <= 0:
        raise ArithmeticError('Return metrics require nonconstant >=7 returns')
    def acf(values, lag):
        centered_values = values - math.fsum(values) / len(values)
        denominator = float(centered_values @ centered_values)
        if denominator <= 0:
            raise ArithmeticError('Undefined ACF')
        return float(centered_values[:-lag] @ centered_values[lag:] / denominator)
    g2 = n * float(np.sum(centered ** 4)) / square_sum ** 2 - 3
    absolute, annual = np.abs(r), cfg['annualization']
    quantile = float(np.quantile(absolute, .99))
    prices = arrays['prices'][start:]
    var_b = float(np.var(base, ddof=1) * annual)
    var_h = float(np.var(hedge, ddof=1) * annual)
    twice_cov = float(2 * np.dot(base - base.mean(), hedge - hedge.mean()) / (n - 1) * annual)
    variance = square_sum / (n - 1) * annual
    variance_error = abs(variance - var_b - var_h - twice_cov)
    cumulative = math.fsum(hedge)
    inventory_change = impact * (holdings[-1] - holdings[start])
    telescope_error = abs(cumulative - inventory_change)
    if variance_error > 2e-12 or telescope_error > 2e-12:
        raise ArithmeticError('Variance or telescoping identity failed')
    nominal = quantity * cfg['initial_price']
    sigma = arrays['estimated_volatility'][start:]
    rho = arrays['noise_correlations'][start:]
    output = {
        'realized_volatility': math.sqrt(variance),
        'hedge_turnover': float(arrays['rebalance_dollars'][start:].sum() / (n * nominal)) if nominal else 0.,
        'hedge_turnover_total': float(arrays['total_dollars'][start:].sum() / (n * nominal)) if nominal else 0.,
        'unit_hedge_turnover': float(arrays['rebalance_units'][start:].mean() / quantity) if quantity else 0.,
        'tail_q99': quantile,
        'tail_expected_shortfall_99': float(absolute[absolute >= quantile].mean()),
        'max_drawdown': float(np.max(1 - prices / np.maximum.accumulate(prices))),
        'excess_kurtosis': float((n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * g2 + 6)),
        'abs_acf_1_5': float(np.mean([acf(absolute, lag) for lag in range(1, 6)])),
        'return_acf_1': acf(r, 1),
        'mean_input_sigma': float(sigma.mean()), 'sd_input_sigma': float(sigma.std(ddof=1)),
        'mean_inverse_sigma': float(np.mean(1 / sigma)),
        'mean_noise_correlation': float(rho.mean()), 'sd_noise_correlation': float(rho.std(ddof=1)),
        'mean_gamma_gain': float(arrays['gamma_gain'][start:].mean()),
        'rms_gamma_gain': float(np.sqrt(np.mean(arrays['gamma_gain'][start:] ** 2))),
        'mean_potential_gamma_gain': float(arrays['potential_gamma_gain'][start:].mean()),
        'rms_potential_gamma_gain': float(np.sqrt(np.mean(arrays['potential_gamma_gain'][start:] ** 2))),
        'mean_aggregate_vanna': float(arrays['aggregate_vanna'][start:].mean()),
        'rms_aggregate_vanna': float(np.sqrt(np.mean(arrays['aggregate_vanna'][start:] ** 2))),
        'positive_aggregate_vanna_fraction': float(np.mean(arrays['aggregate_vanna'][start:] > 0)),
        'mean_d2_positive_fraction': float(arrays['d2_positive_fraction'][start:].mean()),
        'annual_base_variance': var_b, 'annual_hedge_variance': var_h,
        'annual_twice_covariance': twice_cov, 'variance_identity_error': variance_error,
        'price_return_identity_error': price_error, 'stage_return_identity_error': stage_error,
        'hedge_inventory_identity_error': inventory_error, 'telescoping_error': telescope_error,
        'hedge_cumulative_return': cumulative, 'hedge_inventory_change_return': inventory_change,
        'min_dealer_holdings': float(holdings.min()), 'max_dealer_holdings': float(holdings.max()),
    }
    if not all(math.isfinite(v) for v in output.values()):
        raise ArithmeticError('Nonfinite independently calculated metric')
    return output


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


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


def engine_result(task, donor):
    """Adapter kept explicit; the independent v0.5 engine owns its economics."""
    from volmemory.experimental_v05 import MechanismIntervention, run_mechanism
    intervention = MechanismIntervention(
        hedge_impact=task['hedge_impact_scale'],
        sigma_mode='fixed' if task['sigma_mode'] == 'fixed' else 'rolling',
        sigma_source='donor' if task['sigma_mode'] == 'donor' else 'own',
        correlation_source=task['rho_mode'])
    return run_mechanism(
        MarketConfig.from_dict(task['config']), task['seed'],
        intervention=intervention,
        donor_returns=None if donor is None else donor['returns'],
        record_series=True)


def compact_series(series):
    return {key: np.asarray(series[key], dtype=float).copy() for key in PATH_KEYS}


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
    files = ['src/volmemory/market.py', 'src/volmemory/config.py',
             'src/volmemory/black_scholes.py', 'src/volmemory/metrics.py',
             'src/volmemory/experimental_v05.py']
    return {'design': design, 'design_sha256': canonical_hash(design),
            'protocol_sha256': file_hash(ROOT / 'research/mechanism-protocol-v05.md'),
            'engine_files_sha256': {name: file_hash(ROOT / name) for name in files},
            'runner_sha256': file_hash(__file__), 'task_design_sha256': canonical_hash(tasks),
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
    parser.add_argument('--design', type=Path, default=ROOT / 'configs/mechanism_v05.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/mechanism-v05')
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
                    'interpretation': 'Follow-up designed after v0.4; original experiments frozen.'})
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
