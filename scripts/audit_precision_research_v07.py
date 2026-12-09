#!/usr/bin/env python3
"""Independent v0.7 inference and saved-path audit; never runs a market.

Default: portable CSV/JSON/statistical checks, suitable for CI without raw NPZ.
--audit-paths: also read every new NPZ and all reused diagnostic paths.
No production simulation, metric, verification or bootstrap helper is imported.
AI-assisted implementation, OpenAI tools, 2026-12-09.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_key, '1')
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'research/precision-protocol-v07.md'
PROTOCOL_COMMIT = '10c1961347e489685887ab366d684734925e61a2'
PROTOCOL_SHA = 'bf844654129f3e9ef1ad03880a8446cd5bc0cd6ed45aa6ee289d1d93218b639b'
FAMILY = {'precision': ['S0', 'S1', 'R0', 'R1', 'I'],
          'timing': ['T_own', 'T_donor', 'T_interaction']}
SEED = {'precision': 7100000000, 'timing': 7200000000}
SIZE = {'precision': 800, 'timing': 400}
BOOT_SEED = {'precision': 7100990001, 'timing': 7200990001}
LEDGER = ['aggregate_cash', 'aggregate_stock', 'expected_total_cash',
          'absolute_cash_scale', 'absolute_stock_scale']
PATH = ['prices', 'returns', 'base_returns', 'hedge_returns', 'dealer_holdings',
        'estimated_volatility', 'noise_correlations', 'rebalance_units',
        'rebalance_dollars', 'total_units', 'total_dollars', 'gamma_gain',
        'potential_gamma_gain', 'aggregate_vanna', 'd2_positive_fraction']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for piece in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(piece)
    return digest.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def safe_path(root, relative):
    root = Path(root).resolve()
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Unsafe relative path: ' + str(relative))
    p = (root / p).resolve()
    if not p.is_relative_to(root):
        raise ValueError('Path leaves project: ' + str(relative))
    return p


def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


class Audit:
    def __init__(self):
        self.check_count = 0
        self.numeric_comparisons = 0
        self.maximum_absolute_error = 0.0
        self.sections = {}
        self.failures = []
        self.input_sha256 = {}

    def check(self, condition, message):
        self.check_count += 1
        require(condition, message)

    def close(self, actual, expected, message, atol=2e-10, rtol=2e-10):
        actual, expected = np.asarray(actual, float), np.asarray(expected, float)
        self.check(actual.shape == expected.shape, message + ': shape')
        self.check(np.isfinite(actual).all() and np.isfinite(expected).all(), message + ': finite')
        error = np.abs(actual - expected)
        self.numeric_comparisons += actual.size
        if error.size:
            self.maximum_absolute_error = max(self.maximum_absolute_error, float(error.max()))
        self.check(np.all(error <= atol + rtol * np.abs(expected)),
                   message + ': max error ' + str(float(error.max()) if error.size else 0))

    def section(self, name, function):
        try:
            self.sections[name] = {'passed': True, **function()}
        except Exception as error:
            self.sections[name] = {'passed': False, 'error': type(error).__name__ + ': ' + str(error)}
            self.failures.append(name + ': ' + type(error).__name__ + ': ' + str(error))


def direct_acf(values, lag):
    x = np.asarray(values, float)
    centered = x - math.fsum(x) / len(x)
    variance_sum = float(np.dot(centered, centered))
    require(len(x) > lag and variance_sum > 0, 'Undefined ACF')
    return float(np.correlate(centered[:-lag], centered[lag:])[0] / variance_sum)


def direct_moments(values, annualization=252.):
    x = np.asarray(values, float)
    require(x.ndim == 1 and len(x) >= 7 and np.isfinite(x).all(), 'Bad return vector')
    centered = x - math.fsum(x) / len(x)
    variance = float(np.dot(centered, centered)) / (len(x) - 1)
    require(variance > 0, 'Constant return vector')
    absolute = np.abs(x)
    q99 = float(np.quantile(absolute, .99, method='linear'))
    # scipy's unbiased Fisher estimator is independent of the runner's
    # hand-written fourth-moment calculation.
    result = {'realized_volatility': math.sqrt(annualization * variance),
              'excess_kurtosis': float(stats.kurtosis(x, fisher=True, bias=False)),
              'abs_acf_1_5': float(np.mean([direct_acf(absolute, lag) for lag in range(1, 6)])),
              'return_acf_1': direct_acf(x, 1), 'tail_q99': q99,
              'tail_expected_shortfall_99': float(absolute[absolute >= q99].mean())}
    standardized = np.abs(centered / math.sqrt(variance))
    for label, probability in [('90', .9), ('95', .95), ('975', .975), ('99', .99)]:
        result['standardized_abs_q' + label] = float(np.quantile(standardized, probability))
    result['n_tail_exceedances'] = int(np.sum(absolute >= q99))
    return result


def direct_max_t(values, repetitions, seed, probability=.95):
    """Independent centered-block implementation and exact binomial ranks."""
    x = np.asarray(values, float)
    require(x.ndim == 2 and len(x) >= 2 and np.isfinite(x).all(), 'Invalid bootstrap matrix')
    n, k = x.shape
    mean = np.array([math.fsum(x[:, j]) / n for j in range(k)])
    centered = x - mean
    sd = np.sqrt(np.einsum('ij,ij->j', centered, centered) / (n - 1))
    constant = np.ptp(x, axis=0) == 0
    sd[constant] = 0.
    mean[constant] = x[0, constant]
    se = sd / math.sqrt(n)
    maximum = np.empty(repetitions)
    rng = np.random.Generator(np.random.PCG64(seed))
    for first in range(0, repetitions, 113):
        size = min(113, repetitions - first)
        indices = rng.integers(0, n, size=(size, n))
        draw = centered[indices]
        delta = np.sum(draw, axis=1) / n
        residual = draw - delta[:, None, :]
        draw_se = np.sqrt(np.einsum('bnk,bnk->bk', residual, residual) / ((n - 1) * n))
        require(not np.any(draw_se[:, ~constant] == 0), 'Nonconstant column has zero bootstrap SE')
        t = np.zeros_like(delta)
        t[:, ~constant] = delta[:, ~constant] / draw_se[:, ~constant]
        maximum[first:first + size] = np.max(np.abs(t), axis=1)
    ordered = np.sort(maximum)
    q = float(ordered[math.ceil(probability * (repetitions - 1))])
    lower_rank = int(stats.binom.ppf(.025, repetitions, probability))
    upper_rank = int(stats.binom.ppf(.975, repetitions, probability)) + 1
    require(1 <= lower_rank <= upper_rank <= repetitions, 'Invalid order-statistic interval')
    q_band = [float(ordered[lower_rank - 1]), float(ordered[upper_rank - 1])]
    return {'mean': mean, 'sd': sd, 'se': se, 'q': q,
            'interval': np.column_stack((mean - q * se, mean + q * se)),
            'q_band': q_band, 'q_ranks': [lower_rank, upper_rank],
            'constant': constant, 'max_t': maximum}


def expected_tasks(kind, design):
    """Build required coordinates from the protocol, not producer helpers."""
    tasks = []
    for replication in range(design['repetitions']):
        if kind == 'precision':
            coordinates = [('donor', 10, -1, -1, 0., 'own', 'own', None)]
            for a in range(2):
                for b in range(2):
                    for window in (10, 120):
                        coordinates.append((f'factorial-a{a}b{b}', window, a, b, 1.,
                                            'own' if a else 'donor', 'own' if b else 'donor', None))
            coordinates += [('zero_impact', 120, -1, -1, 0., 'own', 'own', None),
                            ('fixed_sigma', 10, -1, -1, 1., 'fixed', 'own', None),
                            ('fixed_sigma', 120, -1, -1, 1., 'fixed', 'own', None)]
        else:
            coordinates = [('donor', 10, 1, -1, 0., 'own', 'own', 'post_background')]
            for b, rho in enumerate(('donor', 'own')):
                for quote in ('start', 'post_background'):
                    for window in (10, 120):
                        coordinates.append((f'timing-{quote}-rho-{rho}', window, 1, b, 1., 'own', rho, quote))
        for scenario, window, a, b, eta, sigma, rho, quote in coordinates:
            cfg = {**design['base_config'], 'window': window}
            task = dict(run_id=f'{"p" if kind == "precision" else "t"}07-r{replication:04d}-{scenario}-w{window:03d}',
                        scenario=scenario, replication=replication, seed=design['seed_base'] + replication,
                        window=window, a=a, b=b, sigma_mode=sigma, rho_mode=rho,
                        hedge_impact_scale=eta, config_sha256=canonical(cfg), config=cfg)
            if quote is not None:
                task['hedge_quote'] = quote
            task['task_sha256'] = canonical(task)
            tasks.append(task)
    return tasks


def validate_rows(rows, tasks):
    expected = {task['run_id']: task for task in tasks}
    require(len(rows) == len(tasks), 'Incomplete fixed budget')
    require(len({row['run_id'] for row in rows}) == len(rows), 'Duplicated run ID')
    require({row['run_id'] for row in rows} == set(expected), 'Unexpected or missing run IDs')
    blocks = {}
    for row in rows:
        task = expected[row['run_id']]
        for key in ('scenario', 'sigma_mode', 'rho_mode', 'config_sha256', 'task_sha256'):
            require(row[key] == str(task[key]), 'Task coordinate differs: ' + row['run_id'] + '/' + key)
        for key in ('replication', 'seed', 'window', 'a', 'b'):
            require(int(row[key]) == task[key], 'Integer coordinate differs: ' + key)
        require(float(row['hedge_impact_scale']) == task['hedge_impact_scale'], 'Impact coordinate differs')
        if 'hedge_quote' in task:
            require(row['hedge_quote'] == task['hedge_quote'], 'Quote coordinate differs')
        require(row['status'] == row['block_control_status'] == 'ok', 'Failed row/block retained: ' + row['run_id'])
        require(not row['error'] and not row['block_control_error'], 'Unreported run error')
        require(len(row['random_tape_sha256']) == len(row['trajectory_sha256']) == 64, 'Missing path/tape hash')
        blocks.setdefault(task['replication'], []).append(row)
    for rep, block in blocks.items():
        require(len({r['random_tape_sha256'] for r in block}) == 1, 'Tape differs inside block ' + str(rep))
    return expected, blocks


def effects_from_rows(kind, blocks):
    d_rows = []
    for replication in sorted(blocks):
        block = {(r['scenario'], int(r['window'])): r for r in blocks[replication]}
        if kind == 'precision':
            d = [float(block[(f'factorial-a{a}b{b}', 10)]['realized_volatility']) -
                 float(block[(f'factorial-a{a}b{b}', 120)]['realized_volatility'])
                 for a in range(2) for b in range(2)]
        else:
            d = [float(block[(f'timing-{quote}-rho-{rho}', 10)]['realized_volatility']) -
                 float(block[(f'timing-{quote}-rho-{rho}', 120)]['realized_volatility'])
                 for quote in ('post_background', 'start') for rho in ('donor', 'own')]
        d_rows.append(d)
    d = np.asarray(d_rows)
    if kind == 'precision':
        effects = np.column_stack((d[:, 2] - d[:, 0], d[:, 3] - d[:, 1],
                                   d[:, 1] - d[:, 0], d[:, 3] - d[:, 2],
                                   d[:, 3] - d[:, 2] - d[:, 1] + d[:, 0]))
    else:
        own, donor = d[:, 3] - d[:, 1], d[:, 2] - d[:, 0]
        effects = np.column_stack((own, donor, own - donor))
    return d, effects


def path_evidence(path, config, eta, quote=None):
    """Independent array formulas for all retained economic/ledger metrics."""
    steps, burn = config['steps'], config['burn_in']
    require(quote in (None, 'start', 'post_background'), 'Unknown hedge quote')
    keys = PATH + LEDGER + (['hedge_observed_prices', 'instantaneous_background_gamma_gain'] if quote else [])
    data = {key: np.asarray(path[key], dtype=float) for key in keys}
    for key, x in data.items():
        length = steps + 1 if key in ['prices', 'dealer_holdings', *LEDGER] else steps
        require(x.shape == (length,) and np.isfinite(x).all(), 'Nonfinite/wrong shape: ' + key)
    prices, r, h, b = [data[k] for k in ('prices', 'returns', 'hedge_returns', 'base_returns')]
    require(np.min(prices) > 0 and np.min(data['estimated_volatility']) > 0, 'Nonpositive prices/sigma')
    holdings = data['dealer_holdings']
    impact = config['price_impact'] * eta
    units = config['n_hedgers'] * config['contract_size'] * config['exposure']
    errors = {'price_return_identity_error': float(np.max(np.abs(np.diff(np.log(prices)) - r))),
              'stage_return_identity_error': float(np.max(np.abs(r - (b + h)))),
              'hedge_inventory_identity_error': float(np.max(np.abs(h - impact * np.diff(holdings))))}
    require(max(errors.values()) < 2e-12, 'Price/stage/hedge inventory identity')
    require(holdings.min() >= -1e-10 and holdings.max() <= units + 1e-10, 'Hedge stock bounds')
    for key in ('noise_correlations', 'd2_positive_fraction'):
        require(data[key].min() >= 0 and data[key].max() <= 1, 'Fraction outside [0,1]')
    for key in ('rebalance_units', 'rebalance_dollars', 'total_units', 'total_dollars'):
        require(data[key].min() >= 0, 'Negative absolute turnover')
    require(np.all(data['rebalance_units'] <= data['total_units'] + 1e-12), 'Unit rebalancing exceeds total')
    require(np.all(data['rebalance_dollars'] <= data['total_dollars'] + 1e-12), 'Dollar rebalancing exceeds total')
    y = r[burn:]
    out = direct_moments(y, config['annualization'])
    for key in list(out):
        if key.startswith('standardized') or key == 'n_tail_exceedances':
            del out[key]
    n = len(y)
    nominal = units * config['initial_price']
    out.update(hedge_turnover=float(np.mean(data['rebalance_dollars'][burn:]) / nominal) if nominal else 0.,
               hedge_turnover_total=float(np.mean(data['total_dollars'][burn:]) / nominal) if nominal else 0.,
               unit_hedge_turnover=float(np.mean(data['rebalance_units'][burn:]) / units) if units else 0.,
               max_drawdown=float(np.max(1 - prices[burn:] / np.maximum.accumulate(prices[burn:]))),
               mean_input_sigma=float(np.mean(data['estimated_volatility'][burn:])),
               sd_input_sigma=float(np.std(data['estimated_volatility'][burn:], ddof=1)),
               mean_inverse_sigma=float(np.mean(1 / data['estimated_volatility'][burn:])),
               mean_noise_correlation=float(np.mean(data['noise_correlations'][burn:])),
               sd_noise_correlation=float(np.std(data['noise_correlations'][burn:], ddof=1)),
               min_dealer_holdings=float(holdings.min()), max_dealer_holdings=float(holdings.max()))
    for source, label in [('gamma_gain', 'gamma_gain'), ('potential_gamma_gain', 'potential_gamma_gain'),
                          ('aggregate_vanna', 'aggregate_vanna')]:
        x = data[source][burn:]
        out['mean_' + label] = float(x.mean())
        out['rms_' + label] = float(np.linalg.norm(x) / math.sqrt(n))
    out['positive_aggregate_vanna_fraction'] = float(np.mean(data['aggregate_vanna'][burn:] > 0))
    out['mean_d2_positive_fraction'] = float(np.mean(data['d2_positive_fraction'][burn:]))
    covariance = np.cov(np.vstack((b[burn:], h[burn:])), ddof=1) * config['annualization']
    out.update(annual_base_variance=float(covariance[0, 0]), annual_hedge_variance=float(covariance[1, 1]),
               annual_twice_covariance=float(2 * covariance[0, 1]),
               hedge_cumulative_return=float(math.fsum(h[burn:])),
               hedge_inventory_change_return=float(impact * (holdings[-1] - holdings[burn])))
    out['variance_identity_error'] = abs(out['realized_volatility'] ** 2 - float(covariance.sum()))
    out['telescoping_error'] = abs(out['hedge_cumulative_return'] - out['hedge_inventory_change_return'])
    require(out['variance_identity_error'] < 2e-12 and out['telescoping_error'] < 2e-12, 'Variance/telescope identity')
    out.update(errors)
    require(np.min(data['absolute_cash_scale']) >= 1 and np.min(data['absolute_stock_scale']) >= 1, 'Ledger scales')
    cash_error = np.abs(data['aggregate_cash'] - data['expected_total_cash'])
    stock_error = np.abs(data['aggregate_stock'])
    agents = sum(config[k] for k in ('n_fundamental', 'n_momentum', 'n_noise', 'n_hedgers'))
    contractual = agents * config['initial_cash'] * np.exp(np.arange(steps + 1) * config['risk_free_rate'] / config['annualization'])
    out.update(aggregate_cash_error=float(cash_error.max()), aggregate_stock_error=float(stock_error.max()),
               aggregate_cash_relative_error=float(np.max(cash_error / data['absolute_cash_scale'])),
               aggregate_stock_relative_error=float(np.max(stock_error / data['absolute_stock_scale'])),
               expected_cash_formula_relative_error=float(np.max(np.abs(data['expected_total_cash'] - contractual) / np.maximum(1., np.abs(contractual)))))
    require(max(out['aggregate_cash_relative_error'], out['aggregate_stock_relative_error']) <= 1e-10, 'Ledger conservation')
    require(out['expected_cash_formula_relative_error'] <= 2e-12, 'Expected cash contract')
    if quote:
        observed = prices[:-1] if quote == 'start' else np.exp(np.log(prices[:-1]) + b)
        require(np.allclose(data['hedge_observed_prices'], observed, rtol=4e-14, atol=0), 'Wrong observed hedge quote')
        gain = np.zeros(steps) if quote == 'start' else data['gamma_gain']
        require(np.array_equal(data['instantaneous_background_gamma_gain'], gain), 'Wrong instantaneous background gamma')
        out['mean_instantaneous_background_gamma_gain'] = float(gain[burn:].mean())
    return out


def audit_provenance(root, kind, manifest, audit):
    spec = manifest['specification']
    audit.check(spec['protocol_sha256'] == PROTOCOL_SHA, 'Frozen protocol SHA')
    config_path = f'configs/{kind}_v07.json'
    audit.check(read_json(root / config_path) == spec['design'], kind + ' config differs from locked manifest')
    audit.check(canonical(spec['design']) == spec['design_sha256'], kind + ' design SHA')
    bindings = dict(spec['engine_files_sha256'])
    bindings[PROTOCOL] = spec['protocol_sha256']
    bindings[f'scripts/run_{kind}_v07.py'] = spec['runner_sha256']
    bindings['scripts/run_mechanism_v05.py'] = spec.get('metric_auditor_sha256', spec.get('adapter_dependency_sha256'))
    bindings['research/dtype-fix-v07.json'] = spec['dtype_fix_record_sha256']
    for relative, expected in bindings.items():
        audit.check(sha(safe_path(root, relative)) == expected, kind + ' changed runtime input ' + relative)
        audit.input_sha256[relative] = expected
    if kind == 'precision':
        audit.check(spec['protocol_commit'] == PROTOCOL_COMMIT, 'Primary protocol commit')
        audit.check(spec['implementation_commit'].startswith('cec434b'), 'Primary implementation commit')
    else:
        sidecar_path = root / 'results/timing-v07/launch_provenance.json'
        sidecar = read_json(sidecar_path)
        audit.check(sidecar['manifest_sha256'] == sha(root / 'results/timing-v07/manifest.json'), 'Timing sidecar manifest SHA')
        audit.check(sidecar['protocol_commit'] == PROTOCOL_COMMIT and sidecar['implementation_and_launch_commit'].startswith('ae5790c'), 'Timing launch commit')
        audit.check(sidecar['runtime_source_sha256'] == bindings, 'Timing sidecar runtime bindings')
        audit.input_sha256['results/timing-v07/launch_provenance.json'] = sha(sidecar_path)
    # Validate the narrowly permitted change without importing the migration helper.
    migration = read_json(root / 'research/dtype-fix-v07.json')
    archive = read_json(root / 'research/archive/v0.5.1/release_manifest.json')
    for relative, entry in migration['sources'].items():
        old = safe_path(root, entry['archived_file']).read_bytes()
        current = safe_path(root, relative).read_bytes()
        audit.check(hashlib.sha256(old).hexdigest() == entry['before_sha256'] == archive['source_sha256'][relative], 'Archived engine differs ' + relative)
        audit.check(hashlib.sha256(current).hexdigest() == entry['after_sha256'], 'Current dtype correction differs')
        needle = b'np.full(nh, cfg.initial_price)'
        audit.check(old.count(needle) == 1 and old.replace(needle, b'np.full(nh, cfg.initial_price, dtype=float)') == current,
                    'More than declared dtype change')
    return spec


def audit_published_tables(folder, published, d, effects, names, d_names, audit):
    """Check every numerical display table without trusting analysis summaries."""
    table = read_csv(folder / 'summary.csv')
    lookup = {row['contrast']: row for row in table}
    audit.check(len(table) == len(lookup) == len(names) + len(d_names), 'Summary table complete/unique')
    for j, name in enumerate(d_names):
        x = d[:, j]
        mean = math.fsum(x) / len(x)
        sd = math.sqrt(math.fsum((float(v) - mean) ** 2 for v in x) / (len(x) - 1))
        se = sd / math.sqrt(len(x))
        width = stats.t.ppf(.975, len(x) - 1) * se
        expected = [mean, se, mean - width, mean + width]
        p = published['descriptive_D'][name]
        audit.close([p['estimate'], p['standard_error'], *p['interval']], expected, 'Descriptive D interval ' + name)
    for name in names + d_names:
        p = published['estimates' if name in names else 'descriptive_D'][name]
        row = lookup[name]
        audit.check(int(row['n_seed_blocks']) == len(effects) and row['scope'] == p['interval_scope'], 'Summary scope/N')
        audit.check(row['status'] == p['status'], 'Summary inference status')
        audit.close([float(row[k]) for k in ('estimate_percentage_points', 'standard_error_percentage_points',
                                           'lower_percentage_points', 'upper_percentage_points')],
                    [p['estimate_percentage_points'], p['standard_error_percentage_points'], *p['interval_percentage_points']],
                    'Summary displayed numbers ' + name)
    prefixes = read_csv(folder / 'prefix_precision.csv')
    allowed = [n for n in (100, 200, 400, 800) if n <= len(effects)]
    audit.check({(int(r['n_seed_blocks']), r['contrast']) for r in prefixes} == {(n, name) for n in allowed for name in names}
                and len(prefixes) == len(allowed) * len(names), 'Fixed descriptive prefix coordinates')
    for row in prefixes:
        n = int(row['n_seed_blocks'])
        x = effects[:n, names.index(row['contrast'])]
        mean = math.fsum(x) / n
        sd = math.sqrt(math.fsum((float(v) - mean) ** 2 for v in x) / (n - 1))
        audit.close([float(row[k]) for k in ('estimate_percentage_points', 'standard_error_percentage_points',
                                           'sample_standard_deviation_percentage_points')],
                    [100 * mean, 100 * sd / math.sqrt(n), 100 * sd], 'Prefix descriptive MCSE')


def audit_experiment(root, kind, audit, audit_paths):
    folder = root / ('results/' + kind + '-v07')
    manifest = read_json(folder / 'manifest.json')
    spec = audit_provenance(root, kind, manifest, audit)
    design = spec['design']
    audit.check(design['repetitions'] == SIZE[kind] and design['seed_base'] == SEED[kind], kind + ' fixed N/seeds')
    audit.check(design['base_config'] == read_json(root / 'configs/mechanism_v05.json')['base_config'], kind + ' changed baseline')
    audit.check(design['bootstrap']['repetitions'] == 50000 and design['bootstrap']['seed'] == BOOT_SEED[kind], kind + ' bootstrap budget')
    tasks = expected_tasks(kind, design)
    audit.check(spec['planned_runs'] == design['planned_runs'] == len(tasks), kind + ' planned budget binding')
    audit.check(canonical(tasks) == spec['task_design_sha256'], kind + ' task design SHA')
    rows = read_csv(folder / 'runs.csv')
    expected, blocks = validate_rows(rows, tasks)
    audit.check(len(rows) == (9600 if kind == 'precision' else 3600), kind + ' run count')
    d, effects = effects_from_rows(kind, blocks)
    if kind == 'precision':
        matrix = np.array([[-1, 0, 1, 0], [0, -1, 0, 1], [-1, 1, 0, 0], [0, 0, -1, 1], [1, -1, -1, 1]])
        audit.check(np.linalg.matrix_rank(matrix) == 3, 'Primary contrast rank')
        audit.close(effects[:, 4], effects[:, 1] - effects[:, 0], 'I=S1-S0', atol=1e-15, rtol=1e-13)
        audit.close(effects[:, 4], effects[:, 3] - effects[:, 2], 'I=R1-R0', atol=1e-15, rtol=1e-13)
        for row in rows:
            for key in ('zero_impact_price_error', 'fixed_sigma_price_error', 'fixed_sigma_holdings_error'):
                audit.check(float(row[key]) == 0, 'Exact primary control ' + row['run_id'])
    else:
        matrix = np.array([[0, -1, 0, 1], [-1, 0, 1, 0], [1, -1, -1, 1]])
        audit.check(np.linalg.matrix_rank(matrix) == 2, 'Timing contrast rank')
        audit.close(effects[:, 2], effects[:, 0] - effects[:, 1], 'Timing difference identity', atol=1e-15, rtol=1e-13)
    csv_effects = read_csv(folder / 'block_effects.csv')
    audit.check(len(csv_effects) == SIZE[kind], kind + ' effect table N')
    csv_effects.sort(key=lambda row: int(row['replication']))
    d_names = ['D00', 'D01', 'D10', 'D11'] if kind == 'precision' else ['D_post_background_donor', 'D_post_background_own', 'D_start_donor', 'D_start_own']
    for i, row in enumerate(csv_effects):
        audit.check(int(row['replication']) == i and int(row['seed']) == SEED[kind] + i, 'Effect table seed order')
        audit.close([float(row[k]) for k in d_names + FAMILY[kind]], np.r_[d[i], effects[i]], kind + ' effect row ' + str(i))
    calculation = direct_max_t(effects, 50000, BOOT_SEED[kind])
    published = read_json(folder / 'analysis.json')
    audit.check(published['bit_generator'] == 'PCG64' and published['confidence'] == .95
                and published['singular_draws_dropped'] == 0, kind + ' bootstrap convention/no dropped draws')
    audit.check(published['manifest_sha256'] == sha(folder / 'manifest.json')
                and published['runs_csv_sha256'] == sha(folder / 'runs.csv')
                and published['design_sha256'] == canonical(design), kind + ' published input provenance')
    for relative, expected_hash in published['analysis_script_sha256'].items():
        audit.check(sha(safe_path(root, relative)) == expected_hash, 'Analysis source SHA ' + relative)
    audit.check(sha(root / 'src/volmemory/inference_v07.py') == published['inference_helper_sha256'], 'Inference helper SHA')
    audit.close(published['contrast_matrix'], matrix, kind + ' published contrast matrix', atol=0, rtol=0)
    audit.check(published['d_order'] == d_names and published['planned_runs'] == len(rows)
                and published['failed_runs'] == 0, kind + ' published planned count/order')
    audit.check(published['family'] == FAMILY[kind] and published['n_seed_blocks'] == SIZE[kind], kind + ' published family')
    audit.check(published['bootstrap_repetitions'] == 50000 and published['bootstrap_seed'] == BOOT_SEED[kind], kind + ' published bootstrap')
    audit.check(published['quantile_method'] == 'higher', kind + ' quantile convention')
    audit.close(published['simultaneous_critical_value'], calculation['q'], kind + ' bootstrap q', atol=2e-9)
    audit.close(published['critical_value_mc_band']['interval'], calculation['q_band'], kind + ' bootstrap q MC band', atol=2e-9)
    audit.check(published['critical_value_mc_band']['order_statistic_ranks_one_based'] == calculation['q_ranks'], kind + ' binomial order ranks')
    audit.check(published['critical_value_mc_band']['confidence'] == .95
                and published['critical_value_mc_band']['probability'] == .95, kind + ' quantile MC probability/coverage')
    for j, name in enumerate(FAMILY[kind]):
        p = published['estimates'][name]
        mean, se = calculation['mean'][j], calculation['se'][j]
        audit.close([p['estimate'], p['sample_standard_deviation'], p['standard_error']],
                    [mean, calculation['sd'][j], se], kind + '/' + name + ' moments')
        audit.close(p['interval'], calculation['interval'][j], kind + '/' + name + ' CI')
        audit.close(p['interval_percentage_points'], 100 * calculation['interval'][j], kind + '/' + name + ' pp CI')
        audit.close([p['estimate_percentage_points'], p['standard_error_percentage_points'], p['halfwidth_percentage_points']],
                    [100 * mean, 100 * se, 100 * calculation['q'] * se], kind + '/' + name + ' pp units')
        qlo, qhi = calculation['q_band']
        audit.close(p['lower_endpoint_mc_band_percentage_points'], 100 * np.array([mean - qhi * se, mean - qlo * se]), name + ' lower endpoint MC')
        audit.close(p['upper_endpoint_mc_band_percentage_points'], 100 * np.array([mean + qlo * se, mean + qhi * se]), name + ' upper endpoint MC')
    audit_published_tables(folder, published, d, effects, FAMILY[kind], d_names, audit)
    paths_checked, scalar_metrics = 0, 0
    metric_max = 0.
    if audit_paths:
        for rep in sorted(blocks):
            block_paths = {}
            for row in blocks[rep]:
                p = safe_path(folder, row['trajectory_file'])
                audit.check(sha(p) == row['trajectory_sha256'], 'NPZ SHA ' + row['run_id'])
                with np.load(p, allow_pickle=False) as package:
                    data = {name: package[name] for name in package.files}
                computed = path_evidence(data, expected[row['run_id']]['config'], float(row['hedge_impact_scale']), row.get('hedge_quote'))
                names = sorted(computed)
                expected_values = np.array([computed[k] for k in names])
                actual_values = np.array([float(row[k]) for k in names])
                metric_max = max(metric_max, float(np.max(np.abs(expected_values - actual_values))))
                audit.close(actual_values, expected_values, 'NPZ metrics ' + row['run_id'], atol=2e-10, rtol=3e-10)
                block_paths[(row['scenario'], int(row['window']))] = data
                paths_checked += 1
                scalar_metrics += len(names)
            if kind == 'precision':
                for left, right, field in [(('donor', 10), ('zero_impact', 120), 'prices'),
                                           (('fixed_sigma', 10), ('fixed_sigma', 120), 'prices'),
                                           (('fixed_sigma', 10), ('fixed_sigma', 120), 'dealer_holdings')]:
                    audit.check(np.array_equal(block_paths[left][field], block_paths[right][field]), 'NPZ exact control block ' + str(rep))
    for name in ('runs.csv', 'manifest.json', 'analysis.json', 'block_effects.csv', 'summary.csv', 'prefix_precision.csv'):
        audit.input_sha256[str((folder / name).relative_to(root))] = sha(folder / name)
    return {'rows': len(rows), 'independent_blocks': len(blocks), 'family': FAMILY[kind],
            'bootstrap_repetitions_recomputed': 50000, 'bootstrap_critical_value': calculation['q'],
            'paths_checked': paths_checked, 'path_scalar_metrics_checked': scalar_metrics,
            'path_metric_maximum_absolute_difference': metric_max,
            'saved_path_scope': 'all planned NPZ' if audit_paths else 'not requested; CSV statistics only'}


def verify_diagnostic_bindings(root, folder, analysis, audit, full):
    skipped = []
    protocol = analysis['provenance']['protocol']
    audit.check(protocol['sha256'] == PROTOCOL_SHA and protocol['commit'] == PROTOCOL_COMMIT
                and sha(root / PROTOCOL) == PROTOCOL_SHA, 'Diagnostic frozen protocol binding')
    for relative, expected in analysis['provenance']['input_sha256'].items():
        audit.input_sha256[str((folder / 'analysis.json').relative_to(root)) + ':' + relative] = expected
        path = safe_path(root, relative)
        if path.is_file() and sha(path) == expected:
            continue
        snapshot = analysis.get('source_snapshots', {}).get(relative)
        if snapshot:
            audit.check(sha(safe_path(folder, snapshot)) == expected, 'Diagnostic source snapshot ' + relative)
        elif not full and relative == 'data/raw/sp500.csv' and not path.exists():
            skipped.append(relative + ': optional raw input absent in portable audit')
        else:
            raise AssertionError('Changed or missing diagnostic input ' + relative)
    for relative, expected in analysis.get('artifact_sha256', {}).items():
        audit.check(sha(safe_path(folder, relative)) == expected, 'Diagnostic output SHA ' + relative)
    if analysis.get('plot_revision'):
        revision = analysis['plot_revision']
        audit.check(sha(safe_path(folder, revision['source_snapshot'])) == revision['source_sha256'], 'Plot-only revision source snapshot')
    audit.input_sha256[str((folder / 'analysis.json').relative_to(root))] = sha(folder / 'analysis.json')
    return skipped


def bind_old_path(meta, source, source_folder, audit):
    """A new diagnostic manifest must point to the exact previously saved row."""
    audit.check(source['status'] == 'ok' and not source['error'], 'Diagnostic uses failed old run')
    for key in ('run_id', 'seed', 'replication', 'trajectory_sha256'):
        audit.check(meta[key] == source[key], 'Diagnostic old-row binding ' + key)
    audit.check(meta['trajectory_file'] == source_folder + '/' + source['trajectory_file'], 'Diagnostic old-path binding')


def audit_horizons(root, audit, full):
    folder = root / 'results/horizons-v07'
    a = read_json(folder / 'analysis.json')
    skipped = verify_diagnostic_bindings(root, folder, a, audit, full)
    manifest = read_csv(folder / 'paths_manifest.csv')
    rows = read_csv(folder / 'paired_horizon_values.csv')
    audit.check(len(manifest) == 1000 and len(rows) == 1500, 'Horizon fixed path/pair count')
    lookup = {(int(r['replication']), int(r['horizon'])): r for r in rows}
    audit.check(len(lookup) == 1500, 'Horizon duplicate pair')
    path_lookup = {(int(r['replication']), int(r['window'])): r for r in manifest}
    audit.check(set(path_lookup) == {(i, w) for i in range(500) for w in (10, 120)}, 'Horizon path coordinates')
    originals = {r['run_id']: r for r in read_csv(root / 'results/extension-v04/runs.csv')}
    for (rep, w), meta in path_lookup.items():
        expected_id = f'replication-baseline-e1.00-w{w:03d}-r{rep:04d}'
        audit.check(meta['run_id'] == expected_id and int(meta['seed']) == 900020000 + rep
                    and int(meta['post_burn_returns']) == 2000, 'Horizon exact original cohort')
        bind_old_path(meta, originals[expected_id], 'results/extension-v04', audit)
    effects = np.empty((500, 3))
    for rep in range(500):
        returns = {}
        if full:
            for w in (10, 120):
                meta = path_lookup[(rep, w)]
                p = safe_path(root, meta['trajectory_file'])
                audit.check(sha(p) == meta['trajectory_sha256'], 'Old horizon NPZ SHA')
                with np.load(p, allow_pickle=False) as z:
                    returns[w] = np.asarray(z['log_returns'], float)
                audit.check(returns[w].shape == (2000,), 'Old horizon already-burned path')
        for j, h in enumerate((1, 5, 21)):
            row = lookup[(rep, h)]
            audit.check(int(row['seed']) == 900020000 + rep, 'Horizon seed pairing')
            audit.check(int(row['nonoverlapping_sums']) == 2000 // h and int(row['trailing_returns_discarded']) == 2000 % h, 'Horizon counts')
            effects[rep, j] = float(row['vol_w10']) - float(row['vol_w120'])
            audit.close([float(row['difference']), float(row['difference_percentage_points'])], [effects[rep, j], 100 * effects[rep, j]], 'Horizon difference units')
            if full:
                vols = [float(np.std(np.add.reduceat(returns[w][:2000 // h * h], np.arange(0, 2000 // h * h, h)), ddof=1) * math.sqrt(252 / h)) for w in (10, 120)]
                audit.close([float(row['vol_w10']), float(row['vol_w120'])], vols, 'Horizon path volatility')
    boot = direct_max_t(effects, 20000, 970400001)
    audit.close(a['bootstrap']['critical_value'], boot['q'], 'Horizon joint q', atol=2e-9)
    for j, estimate in enumerate(a['estimates']):
        audit.check(int(estimate['horizon']) == (1, 5, 21)[j], 'Horizon output order')
        audit.close([estimate['mean_difference'], estimate['mcse'], estimate['lower_joint95'], estimate['upper_joint95']],
                    np.r_[boot['mean'][j], boot['se'][j], boot['interval'][j]], 'Horizon estimates and interval')
    return {'independent_old_seed_pairs': 500, 'horizons': [1, 5, 21], 'bootstrap_repetitions_recomputed': 20000,
            'paths_checked': 1000 if full else 0, 'optional_skips': skipped}


def audit_adequacy(root, audit, full):
    folder = root / 'results/adequacy-v07'
    a = read_json(folder / 'analysis.json')
    skipped = verify_diagnostic_bindings(root, folder, a, audit, full)
    manifest = read_csv(folder / 'paths_manifest.csv')
    moments = read_csv(folder / 'per_path_moments.csv')
    curves = read_csv(folder / 'per_path_acf.csv')
    profiles = read_csv(folder / 'profile_summary.csv')
    audit.check(len(manifest) == 900 and len(moments) == 1800 and len(curves) == 3600, 'Adequacy fixed counts')
    ids = {50, 46, 4, 0, 41, 23, 24, 11, 35, 36}
    key = lambda row: (row['ensemble'], int(row['candidate_id']), int(row['replication']))
    m_lookup = {(key(r), r['period']): r for r in moments}
    c_lookup = {(key(r), r['period'], r['metric']): r for r in curves}
    audit.check(len(m_lookup) == 1800 and len(c_lookup) == 3600, 'Adequacy duplicated metric/curve rows')
    audit.check(sum(r['ensemble'] == 'baseline500' for r in manifest) == 500, 'Adequacy baseline N')
    candidate_ids = {int(r['candidate_id']) for r in manifest if r['ensemble'] != 'baseline500'}
    audit.check(candidate_ids == ids, 'All ten candidate IDs retained')
    expected_coordinates = {('baseline500', 50, rep) for rep in range(500)} | {('candidate40', c, rep) for c in ids for rep in range(40)}
    audit.check({key(r) for r in manifest} == expected_coordinates, 'Adequacy fixed cohort coordinates')
    original_baseline = {r['run_id']: r for r in read_csv(root / 'results/extension-v04/runs.csv')}
    original_candidates = {r['run_id']: r for r in read_csv(root / 'results/calibration-ensemble-v05/runs.csv')}
    for candidate in ids:
        audit.check(sum(r['ensemble'] != 'baseline500' and int(r['candidate_id']) == candidate for r in manifest) == 40, 'Candidate N=40')
    for row in manifest:
        k = key(row)
        ensemble, candidate, rep = k
        baseline = ensemble == 'baseline500'
        expected_id = (f'replication-baseline-e1.00-w020-r{rep:04d}' if baseline
                       else f'validation-c{candidate:02d}-w020-r{rep:03d}')
        audit.check(row['run_id'] == expected_id and int(row['seed']) == (900020000 if baseline else 940100000) + rep
                    and int(row['post_burn_returns']) == (2000 if baseline else 1509), 'Adequacy exact original cohort')
        bind_old_path(row, (original_baseline if baseline else original_candidates)[expected_id],
                      'results/extension-v04' if baseline else 'results/calibration-ensemble-v05', audit)
        if full:
            p = safe_path(root, row['trajectory_file'])
            audit.check(sha(p) == row['trajectory_sha256'], 'Adequacy NPZ hash ' + row['run_id'])
            with np.load(p, allow_pickle=False) as z:
                series = np.asarray(z['log_returns'], float)
            audit.check(len(series) >= 1509, 'Adequacy path horizon')
        for period, length in [('train', 1509), ('late', 752)]:
            record = m_lookup[(k, period)]
            audit.check(int(record['n_returns']) == length and int(record['seed']) == int(row['seed']), 'Adequacy period/seed')
            if full:
                result = direct_moments(series[:length])
                for name, value in result.items():
                    audit.close(float(record[name]), value, 'Adequacy ' + row['run_id'] + '/' + period + '/' + name)
                for metric, x in [('acf_returns', series[:length]), ('acf_absolute_returns', np.abs(series[:length]))]:
                    # Writer uses acf_abs_returns in some older outputs; accept only the two explicit spellings.
                    ck = (k, period, metric)
                    if ck not in c_lookup and metric == 'acf_absolute_returns':
                        ck = (k, period, 'acf_abs_returns')
                    curve = c_lookup[ck]
                    audit.close([float(curve[f'lag_{lag:02d}']) for lag in range(1, 61)],
                                [direct_acf(x, lag) for lag in range(1, 61)], 'Adequacy independent ACF curve')
    moment_groups = {}
    curve_groups = {}
    for row in moments:
        moment_groups.setdefault((row['ensemble'], int(row['candidate_id']), row['period']), []).append(row)
    for row in curves:
        curve_groups.setdefault((row['ensemble'], int(row['candidate_id']), row['period'], row['metric']), []).append(row)
    for (ensemble, candidate, period), cohort in moment_groups.items():
        n = len(cohort)
        lower, upper = (.025, .975) if ensemble == 'baseline500' else (.1, .9)
        for metric, published in a['model'][ensemble][str(candidate)][period]['moments'].items():
            x = np.array([float(row[metric]) for row in cohort])
            mean = math.fsum(x) / n
            sd = math.sqrt(math.fsum((float(v) - mean) ** 2 for v in x) / (n - 1))
            se = sd / math.sqrt(n)
            width = stats.t.ppf(.975, n - 1) * se
            audit.check(published['n'] == n, 'Adequacy scalar cohort N')
            audit.close([published['mean'], published['median'], published['sd_across_paths'], published['mcse_mean']],
                        [mean, float(np.median(x)), sd, se], 'Adequacy scalar mean/median/MCSE')
            audit.close(published['individual_range'], np.quantile(x, [lower, upper]), 'Adequacy scalar individual-path band')
            audit.close(published['mean_ci95_descriptive'], [mean - width, mean + width], 'Adequacy scalar mean descriptive CI')
            audit.check(published['range_probability'] == upper - lower and published['range_quantiles'] == [lower, upper],
                        'Adequacy scalar band meaning')
    for row in profiles:
        cohort = curve_groups[(row['ensemble'], int(row['candidate_id']), row['period'], row['metric'])]
        values = np.array([float(r[f'lag_{int(row["lag"]):02d}']) for r in cohort])
        n = 500 if row['ensemble'] == 'baseline500' else 40
        lower, upper = (.025, .975) if n == 500 else (.1, .9)
        audit.check(len(values) == int(row['n']) == n, 'Adequacy profile N')
        audit.close([float(row['median']), float(row['lower_individual']), float(row['upper_individual']), float(row['range_probability'])],
                    [float(np.median(values)), float(np.quantile(values, lower)), float(np.quantile(values, upper)), upper - lower], 'Adequacy predictive profile quantiles')
    return {'old_baseline_paths': 500, 'old_candidate_paths': 400, 'candidate_independent_blocks': 40,
            'moment_rows': 1800, 'curve_rows': 3600, 'profile_quantile_rows': len(profiles),
            'paths_checked': 900 if full else 0, 'optional_skips': skipped,
            'scope': 'Conditional individual-path bands, not mean confidence intervals or new calibration.'}


def audit_previous_data(root, audit):
    archive = read_json(root / 'research/archive/v0.5.1/release_manifest.json')
    verified = 0
    for section in ('source_sha256', 'artifact_sha256'):
        for relative, expected in archive[section].items():
            if relative.startswith(('results/final/', 'results/extension-v04/', 'results/mechanism-v05/', 'results/calibration-ensemble-v05/')):
                audit.check(sha(safe_path(root, relative)) == expected, 'Old scientific artifact changed ' + relative)
                verified += 1
    old_seeds = set()
    for folder in ('final', 'extension-v04', 'mechanism-v05', 'calibration-ensemble-v05'):
        old_seeds.update(int(r['seed']) for r in read_csv(root / 'results' / folder / 'runs.csv'))
    streams = lambda seeds: seeds | {s ^ 77110033 for s in seeds}
    primary = streams(set(range(SEED['precision'], SEED['precision'] + SIZE['precision'])))
    timing = streams(set(range(SEED['timing'], SEED['timing'] + SIZE['timing'])))
    audit.check(not (primary & timing or primary & streams(old_seeds) or timing & streams(old_seeds)), 'Overlapping RNG initialization namespace')
    return {'old_manifest_entries_verified': verified, 'old_unique_seeds': len(old_seeds), 'disjoint_rng_namespaces': True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--audit-paths', action='store_true')
    parser.add_argument('--section', choices=['all', 'precision', 'timing', 'diagnostics'], default='all')
    args = parser.parse_args(argv)
    root = args.project.resolve()
    audit = Audit()
    audit.section('preserved_scientific_data', lambda: audit_previous_data(root, audit))
    for kind in ('precision', 'timing'):
        if args.section in ('all', kind):
            audit.section(kind, lambda kind=kind: audit_experiment(root, kind, audit, args.audit_paths))
    if args.section in ('all', 'diagnostics'):
        audit.section('horizons', lambda: audit_horizons(root, audit, args.audit_paths))
        audit.section('adequacy', lambda: audit_adequacy(root, audit, args.audit_paths))
    result = {'schema_version': 1, 'passed': not audit.failures, 'status': 'passed' if not audit.failures else 'failed',
              'audit_mode': 'csv_statistics_and_all_saved_paths' if args.audit_paths else 'portable_csv_and_statistics',
              'requested_section': args.section, 'checks': audit.check_count,
              'numeric_comparisons': audit.numeric_comparisons, 'maximum_absolute_error': audit.maximum_absolute_error,
              'sections': audit.sections, 'failures': audit.failures, 'input_sha256': audit.input_sha256,
              'auditor_sha256': sha(__file__),
              'limitations': ['Computational audit, not human peer review or validation of the economic specification.',
                              'Aggregate ledger arrays verify system conservation, not every individual transaction.',
                              'Default portable mode does not read raw NPZ or the original FRED CSV.',
                              'Bootstrap families are separate; joint coverage across all families is not asserted.']}
    destination = args.out or root / 'results/verification/research-v07-audit.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({k: result[k] for k in ('passed', 'checks', 'numeric_comparisons', 'maximum_absolute_error', 'failures')}, ensure_ascii=False))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
