"""Frozen 1600-run CRN calibration audit; never replaces the v0.3 baseline.

AI-assisted implementation, 2026-12-09. Protocol/design frozen in 790aa8c
before economic outcomes. All candidates run all stages regardless of gate.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import time

for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_variable] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
import scipy
from scipy import stats

from volmemory.config import MarketConfig
from volmemory.data import read_sp500, split_sp500
from volmemory.experiments import canonical_hash, file_hash, _engine_hash
from volmemory.market import run_simulation
from volmemory.metrics import return_metrics
from run_extension import independent_path_metrics, METRICS

IDS = [50, 46, 4, 0, 41, 23, 24, 11, 35, 36]
MOMENTS = ['realized_volatility', 'excess_kurtosis', 'abs_acf_1_5']
ALL_MOMENTS = MOMENTS + ['return_acf_1']
PROTOCOL = ROOT / 'research/calibration-protocol-v05.md'
DEFAULT_DESIGN = ROOT / 'configs/calibration_ensemble_v05.json'
COLUMNS = ['run_id', 'stage', 'candidate_id', 'replication', 'seed', 'window', 'exposure',
           'status', 'error', 'failure_diagnostics_json', 'config_sha256', 'elapsed_seconds',
           *METRICS, 'sigma_floor_hits', 'metric_audit_max_abs_error',
           'return_path_max_abs_error', 'trajectory_file', 'trajectory_sha256']


def write_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def make_tasks(design: dict) -> list[dict]:
    """Use frozen cells, never gate membership, when constructing the budget."""
    if design['candidate_ids'] != IDS or not design['all_stages_all_candidates']:
        raise ValueError('Frozen candidate list or all-candidate policy changed')
    expected = [('train', 940000000, [20], 2009),
                ('validation', 940100000, [20], 2009),
                ('effect', 940200000, [10, 120], 2500)]
    if len(design['stages']) != 3:
        raise ValueError('Exactly three frozen stages required')
    tasks = []
    for stage, contract in zip(design['stages'], expected):
        actual = (stage['name'], stage['seed_base'], stage['windows'], stage['steps'])
        if actual != contract or stage['repetitions'] != 40 or stage['burn_in'] != 500 or stage['exposure'] != 1.0:
            raise ValueError('Frozen stage coordinates changed')
        for rep in range(stage['repetitions']):
            for candidate in IDS:
                for window in stage['windows']:
                    config = {**design['base_config'], **design['candidate_parameters'][str(candidate)],
                              'window': window, 'steps': stage['steps'], 'burn_in': stage['burn_in'],
                              'exposure': stage['exposure']}
                    MarketConfig.from_dict(config).validate(production=True)
                    tasks.append(dict(run_id=f"{stage['name']}-c{candidate:02d}-w{window:03d}-r{rep:03d}",
                                      stage=stage['name'], candidate_id=candidate, replication=rep,
                                      seed=stage['seed_base'] + rep, window=window, exposure=stage['exposure'],
                                      config=config, config_sha256=canonical_hash(config)))
    if len(tasks) != 1600 or len({t['run_id'] for t in tasks}) != 1600:
        raise ValueError('The fixed budget must contain 1600 unique rows')
    seeds = {t['seed'] for t in tasks}
    if len(seeds) != 120 or seeds & {s ^ 77110033 for s in seeds}:
        raise ValueError('Seed namespaces overlap')
    return tasks


def verify_inputs(design: dict, tasks: list[dict], output: Path) -> dict:
    for name, digest in design['input_sha256'].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f'Frozen input hash mismatch: {name}')
    if _engine_hash() != design['engine_sha256']:
        raise ValueError('Frozen engine hash mismatch')
    source = json.loads((ROOT / 'results/calibration-v03/calibration_report.json').read_text())
    saved = {item['candidate_id']: item for item in source['screening']}
    if design['base_config'] != source['best_config'] or design['objective'] != source['objective']:
        raise ValueError('Frozen baseline/objective does not match v0.3')
    if design['gate']['moment_keys'] != MOMENTS or design['gate']['tolerance_multiplier'] != 2.0:
        raise ValueError('Frozen moment tolerance changed')
    if design['gate']['mc_confidence'] != .95 or design['gate']['return_acf_absolute_limit'] != .10:
        raise ValueError('Frozen gate confidence/ACF limit changed')
    for candidate in IDS:
        expected = {key: saved[candidate]['config'][key] for key in ('kappa', 'beta', 'noise_sigma')}
        if design['candidate_parameters'][str(candidate)] != expected:
            raise ValueError(f'Candidate {candidate} differs from saved v0.3 candidate')
    periods = split_sp500(read_sp500(ROOT / 'data/raw/sp500.csv'))
    train = periods['train']['log_return'].dropna().to_numpy()
    late = periods['validation']['log_return'].dropna().to_numpy()
    if len(train) != 1509 or len(late) != 752:
        raise ValueError('Frozen historical sample lengths changed')
    targets = return_metrics(train)
    if any(not np.isclose(targets[k], design['target_moments'][k], atol=1e-12, rtol=0) for k in ALL_MOMENTS):
        raise ValueError('Historical target reproduction failed')
    new = {t['seed'] for t in tasks}
    new_namespace = new | {s ^ 77110033 for s in new}
    old = {int(run['seed']) for group in ('screening', 'finalists')
           for candidate in source[group] for run in candidate['runs']}
    audited = []
    for path in sorted((ROOT / 'results').glob('**/runs.csv')):
        if output.resolve() in path.resolve().parents:
            continue
        with path.open(newline='') as handle:
            for row in csv.DictReader(handle):
                if row.get('seed'):
                    old.add(int(row['seed']))
        audited.append(str(path.relative_to(ROOT)))
    if new_namespace & (old | {s ^ 77110033 for s in old}):
        raise ValueError('New seeds overlap old simulation RNG namespaces')
    return {'train': targets, 'late': return_metrics(late), 'train_n': 1509, 'late_n': 752,
            'old_seed_count': len(old), 'old_run_files_checked': audited}


def execute_task(payload):
    task, folder = payload
    out = Path(folder)
    row = {key: value for key, value in task.items() if key != 'config'}
    row.update(status='failed', error='', failure_diagnostics_json='', trajectory_file='', trajectory_sha256='')
    started = time.perf_counter()
    try:
        cfg = MarketConfig.from_dict(task['config'])
        result = run_simulation(cfg, task['seed'], record_series=True)
        series, start = result.series, cfg.burn_in
        orders = np.abs(series['hedge_orders'][start:])
        ordinary = np.where(series['option_events'][start:], 0., orders).sum(axis=1)
        path = dict(log_returns=series['returns'][start:], prices=series['prices'][start:],
                    rebalance_dollars=ordinary * series['hedge_execution_prices'][start:],
                    total_dollars=orders.sum(axis=1) * series['hedge_execution_prices'][start:],
                    rebalance_units=ordinary)
        if len(path['log_returns']) != cfg.steps - cfg.burn_in:
            raise ArithmeticError('Unexpected post-burn sample length')
        independent = independent_path_metrics(path, task['config'])
        if not all(math.isfinite(v) for v in independent.values()):
            raise ArithmeticError('Nonfinite independently calculated metric')
        for name, value in result.metrics.items():
            if not np.isclose(independent[name], value, rtol=2e-10, atol=2e-12):
                raise ArithmeticError(f'Metric cross-check failed: {name}')
        price_error = float(np.max(np.abs(np.diff(np.log(path['prices'])) - path['log_returns'])))
        if price_error > 2e-12:
            raise ArithmeticError('Recorded returns disagree with price path')
        relative = f"paths/{task['run_id']}.npz"
        destination = out / relative
        temporary = destination.with_suffix('.tmp')
        with temporary.open('wb') as handle:
            np.savez_compressed(handle, **path)
        os.replace(temporary, destination)
        row.update(independent, status='ok', sigma_floor_hits=result.diagnostics['sigma_floor_hits'],
                   metric_audit_max_abs_error=max(abs(independent[k] - result.metrics[k]) for k in result.metrics),
                   return_path_max_abs_error=price_error, trajectory_file=relative,
                   trajectory_sha256=file_hash(destination))
    except Exception as exc:
        row['error'] = f'{type(exc).__name__}: {exc}'
        row['failure_diagnostics_json'] = json.dumps(getattr(exc, 'diagnostics', {}), default=str)
    row['elapsed_seconds'] = time.perf_counter() - started
    return row


def read_saved_rows(csv_path: Path, tasks: list[dict], out: Path) -> dict:
    if not csv_path.exists():
        return {}
    planned, existing = {t['run_id']: t for t in tasks}, {}
    with csv_path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise ValueError('Unexpected CSV columns')
        for row in reader:
            key = row['run_id']
            if key not in planned or key in existing or row['status'] not in ('ok', 'failed'):
                raise ValueError('Unplanned, duplicate or invalid saved row')
            task = planned[key]
            for field in ('stage', 'config_sha256'):
                if row[field] != str(task[field]):
                    raise ValueError(f'Saved design coordinate mismatch: {key}/{field}')
            for field in ('candidate_id', 'replication', 'seed', 'window', 'exposure'):
                if float(row[field]) != task[field]:
                    raise ValueError(f'Saved design coordinate mismatch: {key}/{field}')
            if row['status'] == 'ok':
                if row['trajectory_file'] != f'paths/{key}.npz':
                    raise ValueError('Unexpected trajectory path')
                if file_hash(out / row['trajectory_file']) != row['trajectory_sha256']:
                    raise ValueError(f'Saved trajectory hash mismatch: {key}')
                if not all(math.isfinite(float(row[k])) for k in METRICS):
                    raise ValueError('Nonfinite saved successful metric')
            existing[key] = row
    return existing


def mean_summary(values) -> dict:
    values = np.asarray(values, dtype=float)
    if len(values) == 0 or not np.all(np.isfinite(values)):
        return {'n': len(values), 'mean': None, 'sd': None, 'mcse': None, 'mean_ci95': None}
    mean = float(values.mean())
    if len(values) < 2:
        return {'n': len(values), 'mean': mean, 'sd': None, 'mcse': None, 'mean_ci95': None}
    sd = float(values.std(ddof=1))
    se = sd / math.sqrt(len(values))
    half = float(stats.t.ppf(.975, len(values) - 1)) * se
    return {'n': len(values), 'mean': mean, 'sd': sd, 'mcse': se,
            'mean_ci95': [mean - half, mean + half]}


def effect_summary(values) -> dict:
    result = mean_summary(values)
    result['complete_prespecified_pairs'] = len(values) == 40
    result['interpretation'] = 'pointwise descriptive MC interval; no simultaneous guarantee'
    if len(values) != 40:
        result['mcse'] = None
        result['mean_ci95'] = None
        result['interpretation'] = 'selected complete-case mean only; inferential interval suppressed because prespecified pairs failed'
    return result


def audit_saved_paths(rows, tasks, out) -> dict:
    """Reopen every successful NPZ and verify CSV metrics independently."""
    planned = {task['run_id']: task for task in tasks}
    count, checks, max_metric_error, max_return_error = 0, 0, 0., 0.
    required = {'log_returns', 'prices', 'rebalance_dollars', 'total_dollars', 'rebalance_units'}
    for row in rows.values():
        if row['status'] != 'ok':
            continue
        task = planned[row['run_id']]
        n = task['config']['steps'] - task['config']['burn_in']
        with np.load(out / row['trajectory_file'], allow_pickle=False) as arrays:
            if set(arrays.files) != required:
                raise ValueError(f'Unexpected saved array schema: {row["run_id"]}')
            for name in required:
                expected = n + 1 if name == 'prices' else n
                if arrays[name].shape != (expected,) or not np.all(np.isfinite(arrays[name])):
                    raise ValueError(f'Invalid saved array shape/value: {row["run_id"]}/{name}')
            measured = independent_path_metrics(arrays, task['config'])
            error = float(np.max(np.abs(np.diff(np.log(arrays['prices'])) - arrays['log_returns'])))
            if not math.isfinite(error) or error > 2e-12:
                raise ValueError(f'Saved price-return mismatch: {row["run_id"]}')
        for name in METRICS:
            value = float(row[name])
            if not np.isclose(measured[name], value, atol=2e-12, rtol=2e-10):
                raise ValueError(f'Saved metric disagreement: {row["run_id"]}/{name}')
            max_metric_error = max(max_metric_error, abs(measured[name] - value))
            checks += 1
        count += 1
        max_return_error = max(max_return_error, error)
    return {'saved_paths_reopened': count, 'saved_metric_values_recomputed': checks,
            'saved_metric_max_absolute_error': max_metric_error,
            'saved_price_return_max_absolute_error': max_return_error}


def assess_gate(rows: list[dict], design: dict) -> dict:
    valid = [row for row in rows if row['status'] == 'ok'
             and all(math.isfinite(float(row[k])) for k in ALL_MOMENTS)]
    complete = len(rows) == 40 and len(valid) == 40
    moments, reasons = {}, []
    if not complete:
        reasons.append('incomplete_or_failed_replications')
    for key in ALL_MOMENTS:
        summary = mean_summary([float(row[key]) for row in valid])
        target = float(design['target_moments'][key])
        summary['target'] = target
        summary['error'] = None if summary['mean'] is None else summary['mean'] - target
        if key in MOMENTS:
            scale = float(design['objective']['scales'][key])
            summary['scale'] = scale
            summary['tolerance'] = 2 * scale
            center_error = None if summary['mean'] is None else abs(summary['mean'] - target)
        else:
            summary['tolerance'] = .10
            center_error = None if summary['mean'] is None else abs(summary['mean'])
        half = None if summary['mean_ci95'] is None else (summary['mean_ci95'][1] - summary['mean'])
        summary['error_plus_mc_halfwidth'] = None if half is None else center_error + half
        summary['passed'] = bool(complete and half is not None and center_error + half <= summary['tolerance'])
        if not summary['passed']:
            reasons.append(key)
        moments[key] = summary
    objective = None if not complete else sum((moments[k]['error'] / moments[k]['scale']) ** 2 for k in MOMENTS)
    return {'passed': complete and not reasons, 'expected_runs': 40, 'recorded_runs': len(rows),
            'valid_runs': len(valid), 'objective': objective, 'moments': moments, 'failure_reasons': reasons,
            'interpretation': 'fixed engineering tolerance; no simultaneous test or parameter confidence region'}


def rank_bootstrap(arrays: dict, target, scales, seed: int, repetitions: int = 5000) -> dict:
    """Resample complete shared seed-blocks jointly across candidate vectors."""
    ids = list(arrays)
    if not ids:
        return {'eligible_candidate_ids': [], 'ranking': [], 'differences_from_50': []}
    values = [np.asarray(arrays[key], float) for key in ids]
    n = len(values[0])
    if any(a.shape != (n, 3) or not np.all(np.isfinite(a)) for a in values):
        raise ValueError('Rank bootstrap requires complete equally shaped finite seed-block arrays')
    indices = np.random.default_rng(seed).integers(0, n, size=(repetitions, n))
    losses = np.stack([np.sum(((a[indices].mean(axis=1) - target) / scales) ** 2, axis=1) for a in values], axis=1)
    minima = losses == losses.min(axis=1, keepdims=True)
    weights = minima / minima.sum(axis=1, keepdims=True)
    ranking = []
    for i, candidate in enumerate(ids):
        probability = float(weights[:, i].mean())
        ranking.append({'candidate_id': candidate, 'win_frequency': probability,
                        'resampling_frequency_mcse': float(weights[:, i].std(ddof=1) / math.sqrt(repetitions)),
                        'loss_ci95': np.quantile(losses[:, i], [.025, .975]).tolist()})
    contrasts = []
    if 50 in ids:
        ref = ids.index(50)
        for i, candidate in enumerate(ids):
            difference = losses[:, i] - losses[:, ref]
            observed = float(np.sum(((values[i].mean(axis=0) - target) / scales) ** 2)
                             - np.sum(((values[ref].mean(axis=0) - target) / scales) ** 2))
            contrasts.append({'candidate_id': candidate, 'difference_from_50': observed,
                              'bootstrap_ci95': np.quantile(difference, [.025, .975]).tolist()})
    return {'eligible_candidate_ids': ids, 'seed': seed, 'repetitions': repetitions,
            'resampling_unit': 'shared seed-block; same sampled indices for every candidate',
            'interpretation': 'conditional Monte Carlo ranking stability, not model probabilities or parameter confidence',
            'ranking': ranking, 'differences_from_50': contrasts}


def analyze(design, tasks, rows, out, empirical):
    if len(rows) != len(tasks):
        raise ValueError('All 1600 tasks must be recorded before final analysis')
    saved_audit = audit_saved_paths(rows, tasks, out)
    prefix_checks, prefix_max_error = 0, 0.
    grouped = {(stage, candidate): sorted([r for r in rows.values()
               if r['stage'] == stage and int(r['candidate_id']) == candidate],
               key=lambda r: (int(r['replication']), int(r['window'])))
               for stage in ('train', 'validation', 'effect') for candidate in IDS}
    candidates, rank_arrays = [], {'train': {}, 'validation': {}}
    for candidate in IDS:
        record = {'candidate_id': candidate, 'parameters': design['candidate_parameters'][str(candidate)]}
        for stage in ('train', 'validation'):
            group = grouped[(stage, candidate)]
            record[stage] = assess_gate(group, design)
            if record[stage]['valid_runs'] == 40:
                rank_arrays[stage][candidate] = np.array([[float(r[k]) for k in MOMENTS] for r in group])
        late = []
        for row in grouped[('validation', candidate)]:
            if row['status'] != 'ok':
                continue
            with np.load(out / row['trajectory_file']) as arrays:
                prefix = {k: arrays[k][:(753 if k == 'prices' else 752)] for k in arrays.files}
                independent_prefix = independent_path_metrics(prefix, design['base_config'])
                prefix_production = return_metrics(prefix['log_returns'])
                for key in ALL_MOMENTS:
                    if not np.isclose(independent_prefix[key], prefix_production[key], atol=2e-12, rtol=2e-10):
                        raise ValueError(f'Late prefix metric cross-check failed: {row["run_id"]}/{key}')
                    prefix_max_error = max(prefix_max_error, abs(independent_prefix[key] - prefix_production[key]))
                    prefix_checks += 1
                late.append(independent_prefix)
        record['late_prefix_diagnostic'] = {'n_paths': len(late), 'path_length': 752,
            'interpretation': 'dependent prefix of validation paths; already-viewed 2023-2025, no selection',
            'moments': {key: {**mean_summary([r[key] for r in late]), 'target': empirical['late'][key]}
                        for key in ALL_MOMENTS}}
        effects, failed_pairs = [], []
        effect_rows = {(int(r['replication']), int(r['window'])): r for r in grouped[('effect', candidate)]}
        for rep in range(40):
            short, long = effect_rows[(rep, 10)], effect_rows[(rep, 120)]
            if short['status'] != 'ok' or long['status'] != 'ok':
                failed_pairs.append(rep)
                continue
            if int(short['seed']) != int(long['seed']):
                raise ValueError('Broken effect seed pair')
            effects.append({'replication': rep, 'seed': int(short['seed']),
                            'volatility_difference': float(short['realized_volatility']) - float(long['realized_volatility']),
                            'turnover_difference': float(short['hedge_turnover']) - float(long['hedge_turnover'])})
        record['effects'] = {'interpretation': 'descriptive conditional sensitivity; no selection or new hypothesis confirmation',
            'complete_pairs': len(effects), 'failed_replications': failed_pairs,
            'volatility_difference': effect_summary([r['volatility_difference'] for r in effects]),
            'turnover_difference': effect_summary([r['turnover_difference'] for r in effects]), 'pairs': effects}
        candidates.append(record)
    baseline_pairs = {r['replication']: r for r in candidates[0]['effects']['pairs']}
    for record in candidates:
        matched = [r for r in record['effects']['pairs'] if r['replication'] in baseline_pairs]
        record['effects']['difference_from_50'] = {
            key: effect_summary([r[key] - baseline_pairs[r['replication']][key] for r in matched])
            for key in ('volatility_difference', 'turnover_difference')}
    target = np.array([design['target_moments'][k] for k in MOMENTS])
    scales = np.array([design['objective']['scales'][k] for k in MOMENTS])
    admitted = [r['candidate_id'] for r in candidates if r['train']['passed']]
    validation_admitted = [r['candidate_id'] for r in candidates if r['validation']['passed']]
    effect_ranges = {}
    for label, subset in [('all_candidates', candidates), ('train_gate_passed', [r for r in candidates if r['train']['passed']])]:
        effect_ranges[label] = {}
        for key in ('volatility_difference', 'turnover_difference'):
            means = [r['effects'][key]['mean'] for r in subset if r['effects']['complete_pairs'] == 40]
            effect_ranges[label][key] = [min(means), max(means)] if means else None
    analysis = {'schema_version': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'complete_with_failures' if any(r['status'] != 'ok' for r in rows.values()) else 'complete',
        'recorded_runs': len(rows), 'failed_runs': sum(r['status'] != 'ok' for r in rows.values()),
        'train_gate_passed_ids': admitted, 'validation_gate_passed_ids': validation_admitted,
        'empirical': empirical, 'candidates': candidates, 'effect_ranges': effect_ranges,
        'rank_bootstrap': {stage: rank_bootstrap(rank_arrays[stage], target, scales, 940300000 + i)
                           for i, stage in enumerate(('train', 'validation'))},
        'technical': {**saved_audit, 'late_prefix_moment_crosschecks': prefix_checks,
                      'late_prefix_max_absolute_error': prefix_max_error,
                      'max_metric_crosscheck_error': max((float(r['metric_audit_max_abs_error']) for r in rows.values() if r['status'] == 'ok'), default=None),
                      'max_price_return_error': max((float(r['return_path_max_abs_error']) for r in rows.values() if r['status'] == 'ok'), default=None),
                      'sigma_floor_hits': sum(int(r['sigma_floor_hits']) for r in rows.values() if r['status'] == 'ok')},
        'scope': 'finite-candidate sensitivity, not parameter confidence; simulation-independent validation, reused historical data',
        'empty_gate_conclusion': None if admitted else 'No candidate among the ten frozen configurations meets the fixed joint train tolerance. Keep conditional mechanism claims; do not relax filter.',
        'input_artifacts': {'runs_sha256': file_hash(out / 'runs.csv'), 'manifest_sha256': file_hash(out / 'manifest.json')}}
    write_json(out / 'analysis.json', analysis)
    lines = ['# Аудит калибровок v0.5', '',
             f"Записано {len(rows)} из 1600 запусков; ошибок: {analysis['failed_runs']}. Baseline не заменяется.", '',
             f'Train-допуск: {admitted}; независимое повторение допуска: {validation_admitted}.', '',
             'Все кандидаты и эффекты сохранены независимо от допуска. Фиксированный дизайн и публикация всех кандидатов ограничивают отбор удобных результатов; отсутствие p-value само по себе этого не обеспечивает.', '',
             '| ID | train loss | validation loss | train gate | validation gate | D, п.п. | 95% MC-интервал D, п.п. |',
             '|---|---:|---:|---|---|---:|---|']
    for item in candidates:
        effect = item['effects']['volatility_difference']
        def display(value):
            return 'NA' if value is None else f'{value:.6f}'
        interval = effect['mean_ci95']
        ci = 'NA' if interval is None else f'[{100*interval[0]:.4f}; {100*interval[1]:.4f}]'
        d = 'NA' if effect['mean'] is None else f"{100*effect['mean']:.4f}"
        lines.append(f"| {item['candidate_id']} | {display(item['train']['objective'])} | {display(item['validation']['objective'])} | {item['train']['passed']} | {item['validation']['passed']} | {d} | {ci} |")
    lines += ['', 'Gate — инженерная совместимость трёх моментов плюс контроль ACF(r), не тест истинности модели. Интервалы точечные, без совместной гарантии; эффекты описательные. Набор параметров не является доверительной областью. H3 в этом аудите не переоценивается.', '']
    if not admitted:
        lines += ['Ни одна из десяти заранее названных конфигураций не прошла train-фильтр. Вывод ограничивается условным механизмом в модели; пороги не смягчались. Это не доказательство невозможности во всём пространстве параметров.', '']
    (out / 'summary.md').write_text('\n'.join(lines))
    write_json(out / 'output_hashes.json', {name: file_hash(out / name) for name in ('manifest.json', 'runs.csv', 'analysis.json', 'summary.md')})
    return analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, default=DEFAULT_DESIGN)
    parser.add_argument('--out', type=Path, default=ROOT / 'results/calibration-ensemble-v05')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--analyze-only', action='store_true',
                        help='Local reanalysis; requires frozen raw SP500 data, complete runs.csv and every successful saved NPZ')
    args = parser.parse_args()
    if args.workers != 6:
        parser.error('Frozen production design uses exactly six workers')
    if args.prepare_only and args.analyze_only:
        parser.error('Choose prepare-only or analyze-only, not both')
    design, out = json.loads(args.design.read_text()), args.out.resolve()
    tasks = make_tasks(design)
    empirical = verify_inputs(design, tasks, out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'paths').mkdir(exist_ok=True)
    specification = {'design_sha256': file_hash(args.design), 'protocol_sha256': file_hash(PROTOCOL),
        'engine_sha256': _engine_hash(), 'runner_sha256': file_hash(__file__),
        'metric_auditor_sha256': file_hash(ROOT / 'scripts/run_extension.py'),
        'task_design_sha256': canonical_hash({'tasks': tasks}), 'planned_runs': len(tasks),
        'input_sha256': design['input_sha256'], 'versions': {'python': platform.python_version(),
                                                          'numpy': np.__version__, 'scipy': scipy.__version__}}
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())['specification'] != specification:
            raise ValueError('Existing outputs belong to different frozen inputs or implementation')
    else:
        write_json(manifest_path, {'created_at_utc': datetime.now(timezone.utc).isoformat(),
                                  'specification': specification, 'design': design, 'empirical': empirical})
    if args.prepare_only:
        print(f'Prepared exactly {len(tasks)} tasks; no economic simulations run: {manifest_path}', flush=True)
        return
    csv_path = out / 'runs.csv'
    existing = read_saved_rows(csv_path, tasks, out)
    if args.analyze_only and len(existing) != len(tasks):
        raise ValueError('Analyze-only requires all 1600 recorded tasks')
    if not args.analyze_only:
        pending = [(task, str(out)) for task in tasks if task['run_id'] not in existing]
        print(f'{len(existing)} recorded, {len(pending)} pending; fixed budget 1600; no gate-dependent stopping', flush=True)
        if pending:
            with csv_path.open('a' if existing else 'w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=COLUMNS)
                if not existing:
                    writer.writeheader()
                with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context('spawn')) as pool:
                    for count, row in enumerate(pool.map(execute_task, pending, chunksize=4), len(existing) + 1):
                        writer.writerow(row)
                        handle.flush()
                        if count % 25 == 0:
                            os.fsync(handle.fileno())
                        if count % 100 == 0 or count == 1600:
                            print(f'{count}/1600 recorded; latest status {row["status"]}', flush=True)
        existing = read_saved_rows(csv_path, tasks, out)
    result = analyze(design, tasks, existing, out, empirical)
    print(f"Completed {result['recorded_runs']} runs; train gate {result['train_gate_passed_ids']}; validation gate {result['validation_gate_passed_ids']}", flush=True)


if __name__ == '__main__':
    main()
