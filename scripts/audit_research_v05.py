#!/usr/bin/env python3
"""Independent arithmetic/provenance audit of the frozen v0.5 CSV results.

Original AI-assisted implementation, OpenAI tools. No project implementation is
imported except a pure byte-provenance helper; no market path is generated,
and no NPZ or raw market data is needed.
Bootstrap draws use the prescribed PCG64 indices but are evaluated through
multinomial block counts and centered weighted sums, independently of the
production analyzers' sampled-array formulas. This is a double-precision
computational cross-check, not an independent human review or a new study.

Run from any directory: python scripts/audit_research_v05.py --out /tmp/audit.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from volmemory.provenance import historical_source_hash, historical_source_provenance
IDS = [50, 46, 4, 0, 41, 23, 24, 11, 35, 36]
MOMENTS = ['realized_volatility', 'excess_kurtosis', 'abs_acf_1_5']
ALL_MOMENTS = MOMENTS + ['return_acf_1']
RAW_HASH = 'c953a834947844fadd96daaa6860e862fb16dc8b4952bf77c2456569e7c1bcd2'
REVIEWED_EXPERIMENTAL_HASH = '9b55b8c273323564efa85ae950d139233140a132d27a5b7a2252df56396755ca'


def read_json(path):
    return json.loads(Path(path).read_text())


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'),
                         ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def read_rows(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


class Audit:
    def __init__(self):
        self.checks = []
        self.scalar_comparisons = 0

    def check(self, name, condition, **detail):
        self.checks.append({'name': name, 'passed': bool(condition), **detail})

    def compare(self, name, observed, expected, *, atol=2e-12, rtol=2e-11):
        """Compare a computed subset recursively; retain actionable mismatches."""
        errors, absolute_errors = [], []
        count = 0

        def visit(got, wanted, path):
            nonlocal count
            if isinstance(wanted, dict):
                if not isinstance(got, dict):
                    errors.append({'path': path, 'error': 'expected mapping'})
                    return
                for key, value in wanted.items():
                    if key not in got:
                        errors.append({'path': path + '/' + str(key), 'error': 'missing'})
                    else:
                        visit(got[key], value, path + '/' + str(key))
            elif isinstance(wanted, (list, tuple)):
                if not isinstance(got, (list, tuple)) or len(got) != len(wanted):
                    errors.append({'path': path, 'error': 'sequence shape mismatch'})
                else:
                    for i, value in enumerate(wanted):
                        visit(got[i], value, path + '/' + str(i))
            elif isinstance(wanted, (float, np.floating, int, np.integer)) and not isinstance(wanted, (bool, np.bool_)):
                count += 1
                try:
                    a, b = float(got), float(wanted)
                    difference = abs(a - b)
                    absolute_errors.append(difference)
                    if not math.isfinite(a) or not math.isfinite(b) or difference > atol + rtol * abs(b):
                        errors.append({'path': path, 'observed': a, 'expected': b})
                except (ValueError, TypeError):
                    errors.append({'path': path, 'error': 'nonnumeric value'})
            elif got != wanted:
                errors.append({'path': path, 'observed': got, 'expected': wanted})

        visit(observed, expected, '')
        self.scalar_comparisons += count
        self.check(name, not errors, scalar_comparisons=count,
                   maximum_absolute_difference=max(absolute_errors, default=0.0),
                   mismatches=errors[:12], total_mismatches=len(errors))


def scalar_summary(values):
    """Compensated scalar mean and centered sum of squares; no np.std."""
    x = [float(v) for v in values]
    if len(x) < 2 or not all(math.isfinite(v) for v in x):
        raise ValueError('At least two finite observations required')
    n = len(x)
    mean = math.fsum(x) / n
    sd = math.sqrt(math.fsum((v - mean) ** 2 for v in x) / (n - 1))
    mcse = sd / math.sqrt(n)
    halfwidth = float(student_t.ppf(.975, n - 1)) * mcse
    return {'n': n, 'mean': mean, 'sd': sd, 'mcse': mcse,
            'mean_ci95': [mean - halfwidth, mean + halfwidth]}


def quantile(values, q, higher=False):
    """Order statistic / linear interpolation evaluated without np.quantile."""
    ordered = np.sort(np.asarray(values, dtype=float), axis=0)
    position = (len(ordered) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    if higher:
        return ordered[hi]
    return ordered[lo] + (position - lo) * (ordered[hi] - ordered[lo])


def draw_counts(n, repetitions, seed):
    generator = np.random.Generator(np.random.PCG64(seed))
    indices = generator.integers(0, n, size=(repetitions, n))
    return np.array([np.bincount(row, minlength=n) for row in indices], dtype=float)


def verify_coordinates(audit, label, rows, tasks, numeric_fields, string_fields):
    by_id = {row['run_id']: row for row in rows}
    expected_ids = {task['run_id'] for task in tasks}
    audit.check(label + '.unique_complete_design', len(by_id) == len(rows) == len(tasks)
                and set(by_id) == expected_ids, counted_rows=len(rows), planned_rows=len(tasks))
    if len(by_id) != len(rows) or set(by_id) != expected_ids:
        raise ValueError(label + ': incomplete, duplicate, or unplanned rows')
    issues = []
    for task in tasks:
        row = by_id[task['run_id']]
        for field in numeric_fields:
            value = float(row[field])
            if not math.isfinite(value) or value != task[field]:
                issues.append(task['run_id'] + '/' + field)
        for field in string_fields:
            if row[field] != str(task[field]):
                issues.append(task['run_id'] + '/' + field)
    audit.check(label + '.coordinates_and_config_hashes', not issues,
                mismatches=issues[:12], mismatch_count=len(issues))
    audit.check(label + '.all_rows_successful', all(row['status'] == 'ok' and not row['error'].strip() for row in rows))
    hashes = [row['trajectory_sha256'] for row in rows]
    audit.check(label + '.trajectory_hashes_present', all(len(h) == 64 and set(h) <= set('0123456789abcdef') for h in hashes))
    return by_id


def mechanism_tasks(design):
    tasks = []
    branches = [('donor', 10, -1, -1, 0., 'own', 'own')]
    for a in range(2):
        for b in range(2):
            for window in (10, 120):
                branches.append((f'factorial-a{a}b{b}', window, a, b, 1.,
                                 ('donor', 'own')[a], ('donor', 'own')[b]))
    branches += [('zero_impact', 120, -1, -1, 0., 'own', 'own'),
                 ('fixed_sigma', 10, -1, -1, 1., 'fixed', 'own'),
                 ('fixed_sigma', 120, -1, -1, 1., 'fixed', 'own')]
    for rep in range(200):
        for scenario, window, a, b, eta, sigma, rho in branches:
            config = dict(design['base_config'], window=window)
            task = dict(run_id=f'm05-r{rep:04d}-{scenario}-w{window:03d}',
                        scenario=scenario, replication=rep, seed=930000000 + rep,
                        window=window, a=a, b=b, sigma_mode=sigma, rho_mode=rho,
                        hedge_impact_scale=eta, config_sha256=json_hash(config), config=config)
            task['task_sha256'] = json_hash(task)
            tasks.append(task)
    return tasks


def audit_mechanism(root, audit):
    folder = root / 'results/mechanism-v05'
    rows = read_rows(folder / 'runs.csv')
    manifest, published = read_json(folder / 'manifest.json'), read_json(folder / 'analysis.json')
    spec, design = manifest['specification'], read_json(root / 'configs/mechanism_v05.json')
    audit.check('mechanism.frozen_design_and_protocol', spec['design'] == design
                and spec['design_sha256'] == json_hash(design)
                and spec['protocol_sha256'] == file_hash(root / 'research/mechanism-protocol-v05.md'))
    audit.compare('mechanism.prespecified_coordinates', design,
                  {'repetitions': 200, 'seed_base': 930000000, 'windows': [10, 120],
                   'planned_runs_per_block': 12, 'planned_runs': 2400,
                   'base_config': {'steps': 2500, 'burn_in': 500, 'exposure': 1.0},
                   'bootstrap': {'repetitions': 20000, 'seed': 930990001, 'confidence': .95,
                                 'bit_generator': 'PCG64', 'quantile_method': 'higher',
                                 'family': ['C_sigma', 'C_rho', 'C_interaction']}})
    tasks = mechanism_tasks(design)
    audit.check('mechanism.planned_task_hash', json_hash(tasks) == spec['task_design_sha256'] and spec['planned_runs'] == 2400)
    index = verify_coordinates(audit, 'mechanism', rows, tasks,
                               ['replication', 'seed', 'window', 'a', 'b', 'hedge_impact_scale'],
                               ['scenario', 'sigma_mode', 'rho_mode', 'config_sha256', 'task_sha256'])
    audit.check('mechanism.output_hashes', published['runs_csv_sha256'] == file_hash(folder / 'runs.csv')
                and published['design_sha256'] == spec['design_sha256']
                and published['analysis_script_sha256'] == file_hash(root / 'scripts/analyze_mechanism_v05.py'))
    audit.check('mechanism.source_hashes', all(historical_source_hash(root, path) == digest for path, digest in spec['engine_files_sha256'].items())
                and file_hash(root / 'scripts/run_mechanism_v05.py') == spec['runner_sha256'])
    audit.check('mechanism.baseline_unchanged', design['base_config'] == read_json(root / 'configs/baseline.json'))
    audit.check('mechanism.control_statuses', all(r['block_control_status'] == 'ok' and not r['block_control_error'].strip() for r in rows))
    error_fields = ['zero_impact_price_error', 'fixed_sigma_price_error', 'fixed_sigma_holdings_error',
                    'variance_identity_error', 'price_return_identity_error', 'stage_return_identity_error',
                    'hedge_inventory_identity_error', 'telescoping_error']
    errors = {name: max(float(r[name]) for r in rows) for name in error_fields}
    audit.check('mechanism.recorded_path_identity_errors', all(0 <= float(r[k]) <= 2e-12 for r in rows for k in error_fields), maxima=errors)
    summary = {}
    for name, reported in published['descriptive_scenario_means'].items():
        scenario, window_text = name.rsplit('-w', 1)
        selected = [r for r in rows if r['scenario'] == scenario and int(r['window']) == int(window_text)]
        if len(selected) != 200:
            raise ValueError('Mechanism scenario does not have 200 blocks: ' + name)
        summary[name] = {key: math.fsum(float(r[key]) for r in selected) / 200 for key in reported}
    audit.compare('mechanism.all_descriptive_scenario_means', published['descriptive_scenario_means'], summary)
    numeric = list(next(iter(summary.values()))) + ['sigma_floor_hits', 'engine_metric_max_abs_error']
    audit.check('mechanism.finite_metrics', all(math.isfinite(float(r[k])) for r in rows for k in numeric))
    n_quantity = design['base_config']['n_hedgers'] * design['base_config']['contract_size'] * design['base_config']['exposure']
    variance_residual = max(abs(float(r['realized_volatility']) ** 2 - float(r['annual_base_variance'])
                                - float(r['annual_hedge_variance']) - float(r['annual_twice_covariance'])) for r in rows)
    telescope_residual = max(abs(float(r['hedge_cumulative_return']) - float(r['hedge_inventory_change_return'])) for r in rows)
    audit.check('mechanism.CSV_variance_and_telescoping', variance_residual <= 2e-12 and telescope_residual <= 2e-12,
                variance_residual=variance_residual, telescope_residual=telescope_residual)
    audit.check('mechanism.inventory_bounds', all(float(r['min_dealer_holdings']) >= -1e-10
                and float(r['max_dealer_holdings']) <= n_quantity + 1e-10 for r in rows))
    audit.check('mechanism.turnover_bounds', all(0 <= float(r['hedge_turnover']) <= float(r['hedge_turnover_total']) + 1e-12 for r in rows))
    get = lambda rep, branch, window: index[f'm05-r{rep:04d}-{branch}-w{window:03d}']
    d = np.empty((200, 4))
    tape_ok, control_ok = True, True
    for rep in range(200):
        block = [r for r in rows if int(r['replication']) == rep]
        tape_hashes = {r['random_tape_sha256'] for r in block}
        tape_ok &= len(tape_hashes) == 1 and all(len(h) == 64 and set(h) <= set('0123456789abcdef') for h in tape_hashes)
        donor, zero = get(rep, 'donor', 10), get(rep, 'zero_impact', 120)
        fixed_short, fixed_long = get(rep, 'fixed_sigma', 10), get(rep, 'fixed_sigma', 120)
        # Price-only summaries must match at eta=0; dealer sigma/trades may differ.
        for key in ['realized_volatility', 'tail_q99', 'tail_expected_shortfall_99', 'max_drawdown',
                    'excess_kurtosis', 'abs_acf_1_5', 'return_acf_1', 'mean_noise_correlation', 'sd_noise_correlation']:
            control_ok &= float(donor[key]) == float(zero[key])
        for key in numeric:
            control_ok &= float(fixed_short[key]) == float(fixed_long[key])
        for a in range(2):
            for b in range(2):
                branch = f'factorial-a{a}b{b}'
                d[rep, 2 * a + b] = float(get(rep, branch, 10)['realized_volatility']) - float(get(rep, branch, 120)['realized_volatility'])
    audit.check('mechanism.identical_innovation_tapes_within_blocks', tape_ok)
    audit.check('mechanism.CSV_cross_window_controls', control_ok)
    # Explicit scalar contrasts avoid importing or sharing the production matrix.
    contrasts = np.column_stack((d[:, 3] - d[:, 1], d[:, 3] - d[:, 2],
                                 d[:, 3] - d[:, 2] - d[:, 1] + d[:, 0]))
    values = np.column_stack((d, contrasts))
    summaries = [scalar_summary(values[:, j]) for j in range(7)]
    means = np.array([s['mean'] for s in summaries])
    se = np.array([s['mcse'] for s in summaries])
    counts = draw_counts(200, 20000, 930990001)
    centered = values - means
    weighted_sum = counts @ centered
    residual_ss = counts @ (centered * centered) - weighted_sum * weighted_sum / 200
    bootstrap_se = np.sqrt(residual_ss / (200 * 199))
    if np.any(bootstrap_se <= 0) or not np.isfinite(bootstrap_se).all():
        raise ArithmeticError('Singular/nonfinite independent bootstrap draw')
    pivots = (weighted_sum / 200) / bootstrap_se
    critical = float(quantile(np.max(np.abs(pivots[:, 4:]), axis=1), .95, higher=True))
    computed = {'n_seed_blocks': 200, 'bootstrap_repetitions': 20000, 'bootstrap_seed': 930990001,
                'bit_generator': 'PCG64', 'confidence': .95, 'quantile_method': 'higher',
                'simultaneous_critical_value': critical,
                'family': ['C_sigma', 'C_rho', 'C_interaction'], 'singular_draws_dropped': 0,
                'planned_runs': 2400, 'failed_runs': 0, 'descriptive_D': {}, 'primary_C': {}}
    for j, name in enumerate(['D00', 'D01', 'D10', 'D11', 'C_sigma', 'C_rho', 'C_interaction']):
        if j < 4:
            low = means[j] - float(quantile(pivots[:, j], .975, higher=True)) * se[j]
            high = means[j] - float(quantile(pivots[:, j], .025, higher=True)) * se[j]
        else:
            low, high = means[j] - critical * se[j], means[j] + critical * se[j]
        record = {'estimate': float(means[j]), 'standard_error': float(se[j]),
                  'interval': [float(low), float(high)], 'estimate_percentage_points': float(100 * means[j]),
                  'interval_percentage_points': [float(100 * low), float(100 * high)],
                  'status': 'ok', 'excludes_zero': bool(low > 0 or high < 0),
                  'interval_scope': 'pointwise_descriptive' if j < 4 else 'simultaneous_family_of_three'}
        computed['descriptive_D' if j < 4 else 'primary_C'][name] = record
    audit.compare('mechanism.independent_bootstrap_and_intervals', published, computed)
    audit.compare('mechanism.recorded_upstream_path_audit', published['path_audit'],
                  {'paths_checked': 2400, 'control_seed_blocks_checked': 200})
    audit.check('mechanism.upstream_path_audit_error', published['path_audit']['maximum_metric_absolute_difference'] <= 2e-10
                and published['path_audit']['maximum_cross_window_control_error'] <= 2e-12)
    computed['bootstrap_calculation'] = 'Shared PCG64 block indices, multinomial counts, independently centered weighted sums, explicit order-statistic quantiles.'
    return computed, {int(r['seed']) for r in rows}


def calibration_tasks(design):
    tasks = []
    for stage, seed_base, windows, steps in [('train', 940000000, [20], 2009),
                                           ('validation', 940100000, [20], 2009),
                                           ('effect', 940200000, [10, 120], 2500)]:
        for rep in range(40):
            for candidate in IDS:
                for window in windows:
                    config = dict(design['base_config'])
                    config.update(design['candidate_parameters'][str(candidate)])
                    config.update(window=window, steps=steps, burn_in=500, exposure=1.0)
                    tasks.append({'run_id': f'{stage}-c{candidate:02d}-w{window:03d}-r{rep:03d}',
                                  'stage': stage, 'candidate_id': candidate, 'replication': rep,
                                  'seed': seed_base + rep, 'window': window, 'exposure': 1.0,
                                  'config': config, 'config_sha256': json_hash(config)})
    return tasks


def audit_calibration(root, audit):
    folder = root / 'results/calibration-ensemble-v05'
    rows = read_rows(folder / 'runs.csv')
    manifest, published = read_json(folder / 'manifest.json'), read_json(folder / 'analysis.json')
    design = read_json(root / 'configs/calibration_ensemble_v05.json')
    source = read_json(root / 'results/calibration-v03/calibration_report.json')
    spec = manifest['specification']
    audit.check('calibration.frozen_design_protocol_hash', manifest['design'] == design
                and spec['design_sha256'] == file_hash(root / 'configs/calibration_ensemble_v05.json')
                and spec['protocol_sha256'] == file_hash(root / 'research/calibration-protocol-v05.md'))
    audit.check('calibration.output_hashes', published['input_artifacts']['runs_sha256'] == file_hash(folder / 'runs.csv')
                and published['input_artifacts']['manifest_sha256'] == file_hash(folder / 'manifest.json'))
    audit.compare('calibration.empirical_targets_consistent', manifest['empirical']['train'], design['target_moments'])
    audit.compare('calibration.empirical_record_consistent', published['empirical'], manifest['empirical'])
    audit.check('calibration.original_objective_and_baseline', design['base_config'] == source['best_config']
                and design['objective'] == source['objective'] and design['target_moments'] == source['target_moments'])
    audit.check('calibration.raw_data_identity', design['input_sha256']['data/raw/sp500.csv'] == RAW_HASH
                and spec['input_sha256'] == design['input_sha256'])
    tracked_inputs = {name: digest for name, digest in design['input_sha256'].items() if not name.startswith('data/raw/')}
    audit.check('calibration.tracked_input_hashes', all(file_hash(root / p) == h for p, h in tracked_inputs.items()))
    old_candidates = {item['candidate_id']: item for item in source['screening']}
    first_ten = [x['candidate_id'] for x in sorted(source['screening'], key=lambda x: float('inf') if x['objective'] is None else x['objective'])[:10]]
    audit.check('calibration.first_ten_original_screening_candidates', first_ten == IDS == design['candidate_ids'])
    audit.check('calibration.candidate_parameters_unchanged', all(design['candidate_parameters'][str(cid)] ==
                {key: old_candidates[cid]['config'][key] for key in ('kappa', 'beta', 'noise_sigma')} for cid in IDS))
    audit.compare('calibration.fixed_gate', design['gate'], {'moment_keys': MOMENTS, 'tolerance_multiplier': 2.0,
                  'mc_confidence': .95, 'return_acf_absolute_limit': .10})
    audit.check('calibration.no_gate_dependent_budget', design['all_stages_all_candidates']
                and design['minimum_runs'] == design['maximum_runs'] == 1600)
    tasks = calibration_tasks(design)
    audit.check('calibration.planned_task_hash', json_hash({'tasks': tasks}) == spec['task_design_sha256'] and spec['planned_runs'] == 1600)
    index = verify_coordinates(audit, 'calibration', rows, tasks,
                               ['candidate_id', 'replication', 'seed', 'window', 'exposure'], ['stage', 'config_sha256'])
    core_hash = json_hash({name: historical_source_hash(root, 'src/volmemory/' + name)
                          for name in ['config.py', 'market.py', 'black_scholes.py', 'metrics.py']})
    audit.check('calibration.source_hashes', core_hash == design['engine_sha256'] == spec['engine_sha256']
                and spec['runner_sha256'] == file_hash(root / 'scripts/calibration_ensemble_v05.py')
                and spec['metric_auditor_sha256'] == file_hash(root / 'scripts/run_extension.py'))
    metric_names = ['realized_volatility', 'hedge_turnover', 'hedge_turnover_total', 'unit_hedge_turnover',
                    'tail_q99', 'tail_expected_shortfall_99', 'max_drawdown', 'excess_kurtosis',
                    'abs_acf_1_5', 'return_acf_1', 'sigma_floor_hits', 'metric_audit_max_abs_error', 'return_path_max_abs_error']
    audit.check('calibration.finite_metrics', all(math.isfinite(float(r[k])) for r in rows for k in metric_names))
    audit.check('calibration.recorded_path_errors', all(0 <= float(r['metric_audit_max_abs_error']) <= 2e-10
                and 0 <= float(r['return_path_max_abs_error']) <= 2e-12 for r in rows))
    reported_candidates = {r['candidate_id']: r for r in published['candidates']}
    audit.check('calibration.exact_reported_candidate_ids', len(published['candidates']) == 10 and set(reported_candidates) == set(IDS))
    target = np.array([manifest['empirical']['train'][k] for k in MOMENTS])
    scales = np.array([design['objective']['scales'][k] for k in MOMENTS])
    train_arrays, validation_arrays, computed_candidates = [], [], []
    effect_vectors = {}
    admitted = {'train': [], 'validation': []}
    for cid in IDS:
        expected = {'candidate_id': cid, 'parameters': design['candidate_parameters'][str(cid)]}
        for stage, ensemble in [('train', train_arrays), ('validation', validation_arrays)]:
            sample = [index[f'{stage}-c{cid:02d}-w020-r{r:03d}'] for r in range(40)]
            ensemble.append(np.array([[float(row[k]) for k in MOMENTS] for row in sample]))
            moments, failed = {}, []
            for key in ALL_MOMENTS:
                out = scalar_summary([row[key] for row in sample])
                desired = float(manifest['empirical']['train'][key])
                error = out['mean'] - desired
                tolerance = 2 * float(design['objective']['scales'][key]) if key in MOMENTS else .10
                center = abs(error) if key in MOMENTS else abs(out['mean'])
                bound = center + float(student_t.ppf(.975, 39)) * out['mcse']
                out.update(target=desired, error=error, tolerance=tolerance, error_plus_mc_halfwidth=bound, passed=bool(bound <= tolerance))
                if key in MOMENTS:
                    out['scale'] = design['objective']['scales'][key]
                if not out['passed']:
                    failed.append(key)
                moments[key] = out
            objective = math.fsum((moments[k]['error'] / moments[k]['scale']) ** 2 for k in MOMENTS)
            expected[stage] = {'passed': not failed, 'expected_runs': 40, 'recorded_runs': 40, 'valid_runs': 40,
                               'objective': objective, 'moments': moments, 'failure_reasons': failed}
            if not failed:
                admitted[stage].append(cid)
        pairs = []
        for rep in range(40):
            short, long = [index[f'effect-c{cid:02d}-w{w:03d}-r{rep:03d}'] for w in (10, 120)]
            pairs.append({'replication': rep, 'seed': 940200000 + rep,
                          'volatility_difference': float(short['realized_volatility']) - float(long['realized_volatility']),
                          'turnover_difference': float(short['hedge_turnover']) - float(long['hedge_turnover'])})
        effect_vectors[cid] = {key: np.array([p[key] for p in pairs]) for key in ['volatility_difference', 'turnover_difference']}
        expected['effects'] = {'complete_pairs': 40, 'failed_replications': [], 'pairs': pairs}
        for key, values in effect_vectors[cid].items():
            expected['effects'][key] = dict(scalar_summary(values), complete_prespecified_pairs=True)
        expected['effects']['difference_from_50'] = {
            key: dict(scalar_summary(values - effect_vectors[50][key]), complete_prespecified_pairs=True)
            for key, values in effect_vectors[cid].items()}
        audit.compare(f'calibration.candidate_{cid}_gate_effects_pairs', reported_candidates[cid], expected)
        computed_candidates.append(expected)
        # Prefix path values are not in the tracked CSV, so only provenance,
        # scope, and sample length can be checked here; see limitations below.
        late = reported_candidates[cid]['late_prefix_diagnostic']
        audit.compare(f'calibration.candidate_{cid}_late_scope', late, {'n_paths': 40, 'path_length': 752})
        audit.compare(f'calibration.candidate_{cid}_late_targets',
                      {k: v['target'] for k, v in late['moments'].items()}, manifest['empirical']['late'])
    ranks = {}
    for stage_index, (stage, arrays) in enumerate([('train', train_arrays), ('validation', validation_arrays)]):
        values = np.array(arrays)  # candidate, block, moment
        counts = draw_counts(40, 5000, 940300000 + stage_index)
        losses = np.empty((5000, 10))
        for c in range(10):
            moments = counts @ values[c] / 40
            errors = (moments - target) / scales
            losses[:, c] = np.einsum('ij,ij->i', errors, errors)
        winner_weights = np.zeros_like(losses)
        for j in range(5000):
            winners = np.flatnonzero(losses[j] == min(losses[j]))
            winner_weights[j, winners] = 1.0 / len(winners)
        ranking, differences = [], []
        for j, cid in enumerate(IDS):
            frequency = scalar_summary(winner_weights[:, j])
            ranking.append({'candidate_id': cid, 'win_frequency': frequency['mean'],
                            'resampling_frequency_mcse': frequency['mcse'],
                            'loss_ci95': [float(quantile(losses[:, j], .025)), float(quantile(losses[:, j], .975))]})
            contrast = losses[:, j] - losses[:, 0]
            difference = computed_candidates[j][stage]['objective'] - computed_candidates[0][stage]['objective']
            differences.append({'candidate_id': cid, 'difference_from_50': difference,
                                'bootstrap_ci95': [float(quantile(contrast, .025)), float(quantile(contrast, .975))]})
        ranks[stage] = {'eligible_candidate_ids': IDS, 'seed': 940300000 + stage_index, 'repetitions': 5000,
                        'ranking': ranking, 'differences_from_50': differences}
        audit.compare('calibration.' + stage + '_joint_rank_bootstrap', published['rank_bootstrap'][stage], ranks[stage])
    ranges = {}
    for label, candidate_ids in [('all_candidates', IDS), ('train_gate_passed', admitted['train'])]:
        ranges[label] = {}
        for key in ['volatility_difference', 'turnover_difference']:
            means = [scalar_summary(effect_vectors[cid][key])['mean'] for cid in candidate_ids]
            ranges[label][key] = [min(means), max(means)] if means else None
    audit.compare('calibration.completion_and_gate_membership', published,
                  {'status': 'complete', 'recorded_runs': 1600, 'failed_runs': 0,
                   'train_gate_passed_ids': admitted['train'], 'validation_gate_passed_ids': admitted['validation'],
                   'effect_ranges': ranges})
    audit.compare('calibration.recorded_upstream_path_audit', published['technical'],
                  {'saved_paths_reopened': 1600, 'saved_metric_values_recomputed': 16000, 'late_prefix_moment_crosschecks': 1600,
                   'sigma_floor_hits': sum(int(r['sigma_floor_hits']) for r in rows)})
    audit.check('calibration.upstream_path_audit_errors', all(published['technical'][k] <= 2e-10 for k in
                ['saved_metric_max_absolute_error', 'saved_price_return_max_absolute_error', 'late_prefix_max_absolute_error']))
    return {'recorded_runs': 1600, 'independent_seed_blocks_per_stage': 40,
            'train_gate_passed_ids': admitted['train'], 'validation_gate_passed_ids': admitted['validation'],
            'candidates': computed_candidates, 'effect_ranges': ranges, 'rank_bootstrap': ranks}, {int(r['seed']) for r in rows}


def source_review(root, audit):
    provenance = historical_source_provenance(root, 'src/volmemory/experimental_v05.py')
    digest = provenance['historical_sha256']
    audit.check('source_review.applies_to_reviewed_engine_bytes', digest == REVIEWED_EXPERIMENTAL_HASH)
    tests = read_json(root / 'results/verification/tests-v05.json')
    transcript = (root / 'results/verification/tests-v05.txt').read_text()
    evidence = ['test_exact_frozen_baseline_parity_three_full_horizon_paths',
                'test_donor_sigma_and_correlation_reconstructed_from_past_only',
                'test_future_donor_changes_cannot_change_current_or_previous_decisions',
                'test_no_impact_keeps_window_prices_exact_and_hedges_active',
                'test_fixed_sigma_window_identity_includes_contracts_and_accounts']
    passed_names = [name for name in evidence if any(name in line and line.rstrip().endswith('... ok') for line in transcript.splitlines())]
    audit.check('source_review.saved_engine_regression_evidence', tests['passed'] and tests['failures'] == 0
                and tests['errors'] == 0 and len(passed_names) == len(evidence),
                evidence_tests=passed_names, scope='Previously executed evidence inspected; not rerun by this audit.')
    return {
        'experimental_source_sha256': digest,
        'source_provenance': provenance,
        'routing': 'a=0 selects donor rolling sigma; b=0 selects donor EWMA correlation. All factorial branches retain their own S*, strikes and background signals.',
        'lag': 'sigma uses history[t-window:t]. Correlation for step t uses stored variance from earlier returns; donor[t] updates variance only after step-t orders and price.',
        'impact_switch': 'eta=0 computes and executes dealer orders and updates stocks/cash/reserve. Only dealer price impact is removed. Background price impact and all shocks remain.',
        'baseline_parity': 'eta=1 and own histories retain frozen aggregate-order summation and price arithmetic. Saved regression evidence checks exact legacy metrics, diagnostics and all legacy arrays on three full 2500-step paths.',
        'baseline_parity_scope': 'Code review plus recorded regression evidence; this auditor does not generate or independently replay market paths.',
        'model_scope': 'D00 still includes time-varying input sigma, gamma/vanna, moneyness, roll and own fundamental/momentum propagation. Contrasts are interventions in this model, not additive causal shares.',
        'material_code_defects_found': [{'issue': 'Integer initial_price caused integer strike storage',
                                         'corrected_by': 'research/dtype-fix-v07.json',
                                         'published_float_baseline_affected': False}]}



def audit_all(root):
    audit = Audit()
    output = {'schema_version': 1, 'audit_implementation': 'independent CSV arithmetic, double precision, AI-assisted',
              'market_simulations_run_by_audit': 0, 'counted_rows': {}, 'mechanism': None, 'calibration': None}
    mechanism_seeds, calibration_seeds = set(), set()
    for label, operation in [('mechanism', audit_mechanism), ('calibration', audit_calibration)]:
        try:
            result, seeds = operation(root, audit)
            output[label] = result
            output['counted_rows'][label] = 2400 if label == 'mechanism' else 1600
            if label == 'mechanism':
                mechanism_seeds = seeds
            else:
                calibration_seeds = seeds
        except Exception as error:
            audit.check(label + '.audit_execution', False, error=type(error).__name__ + ': ' + str(error))
    try:
        output['source_review'] = source_review(root, audit)
        prior = read_json(root / 'results/calibration-v03/calibration_report.json')
        old = {int(run['seed']) for group in ['screening', 'finalists'] for item in prior[group] for run in item['runs']}
        for name in ['results/final/runs.csv', 'results/extension-v04/runs.csv']:
            old.update(int(row['seed']) for row in read_rows(root / name))
        mechanism_namespace = mechanism_seeds | {s ^ 77110033 for s in mechanism_seeds}
        calibration_namespace = calibration_seeds | {s ^ 77110033 for s in calibration_seeds}
        old_namespace = old | {s ^ 77110033 for s in old}
        audit.check('seeds.independent_namespaces', len(mechanism_namespace) == 400 and len(calibration_namespace) == 240
                    and not mechanism_namespace & calibration_namespace
                    and not (mechanism_namespace | calibration_namespace) & old_namespace,
                    mechanism_independent_blocks=len(mechanism_seeds), calibration_distinct_seed_blocks=len(calibration_seeds),
                    old_distinct_seeds=len(old), companion_rng_rule='seed XOR 77110033')
    except Exception as error:
        audit.check('provenance.audit_execution', False, error=type(error).__name__ + ': ' + str(error))
    output['checks'] = audit.checks
    output['check_count'] = len(audit.checks)
    output['scalar_comparisons'] = audit.scalar_comparisons
    output['failed_checks'] = [item['name'] for item in audit.checks if not item['passed']]
    output['passed'] = not output['failed_checks'] and output['counted_rows'] == {'mechanism': 2400, 'calibration': 1600}
    output['status'] = 'passed' if output['passed'] else 'failed'
    output['known_limitations'] = [
        'Independent implementation of the arithmetic on the same recorded simulations; not new independent research samples or independent human review.',
        'NumPy PCG64 and SciPy Student quantiles are shared numerical libraries. Means, variances, contrasts, block-weighted resampling and quantile interpolation are implemented separately; no production analyzer, runner or bootstrap function is imported.',
        'No raw FRED CSV or NPZ path is needed or reopened. Historical empirical moments and raw-data identity are checked against frozen tracked metadata, not independently re-estimated here.',
        'Per-run path and accounting checks were performed by the producers. This audit verifies their recorded errors, identities recoverable from CSV, and saved regression evidence; full trajectories are outside this computational audit.',
        'Late-period prefix moments are not in runs.csv: only their sample lengths, historical targets and recorded upstream cross-checks are verified here, not their numerical means or intervals.',
        'Bootstrap and Student intervals are approximate Monte Carlo uncertainty at fixed specifications. They do not include historical-data, parameter or model uncertainty.',
        'The v0.5 designs follow viewed v0.3/v0.4 results; they are not the original preregistration. Ten candidate configurations are not a parameter confidence region; 0/10 passing a fixed engineering filter does not establish impossibility for the entire model class.',
        'Non-exclusion of zero does not establish equality. The three intervention contrasts are not additive causal shares; D00 is not pure gamma.']
    inputs = ['results/mechanism-v05/runs.csv', 'results/mechanism-v05/manifest.json', 'results/mechanism-v05/analysis.json',
              'results/calibration-ensemble-v05/runs.csv', 'results/calibration-ensemble-v05/manifest.json', 'results/calibration-ensemble-v05/analysis.json']
    output['input_sha256'] = {name: file_hash(root / name) for name in inputs if (root / name).is_file()}
    output['auditor_sha256'] = file_hash(__file__)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    result = audit_all(args.project.resolve())
    destination = args.out or args.project / 'results/verification/research-v05-audit.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({key: result[key] for key in ['passed', 'check_count', 'scalar_comparisons', 'counted_rows', 'failed_checks']}))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
