#!/usr/bin/env python3
"""Finite, descriptive adequacy diagnostics from frozen saved market paths.

No market model is run and no parameter is fitted. The main ensemble is the
500 original baseline w=20,e=1 replications; the ten-candidate appendix uses
the distinct 40-block v0.5 validation ensemble. Prefixes of one path are
dependent, never extra replications. See research/precision-protocol-v07.md.

Original implementation assisted by OpenAI tools, 2026-12-09.
Methods: Cont (2001), doi:10.1080/713665670; Franke/Westerhoff (2012),
doi:10.1016/j.jedc.2011.10.004. These motivate diagnostics, not the chosen
grids, finite-sample confidence guarantees, or a claim of market validation.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volmemory.data import read_sp500, split_sp500
from volmemory.metrics import return_metrics

IDS = (50, 46, 4, 0, 41, 23, 24, 11, 35, 36)
LAGS = np.arange(1, 61)
TAIL_PROBABILITIES = np.array([.90, .95, .975, .99])
PERIODS = {'train': 1509, 'late': 752}
PERIOD_LABELS = {'train': '2017–2022 · T = 1509', 'late': '2023–2025 · T = 752'}
MOMENTS = ('realized_volatility', 'excess_kurtosis', 'abs_acf_1_5', 'return_acf_1')
SCALARS = (*MOMENTS, 'tail_q99', 'tail_expected_shortfall_99',
           'standardized_abs_q90', 'standardized_abs_q95',
           'standardized_abs_q975', 'standardized_abs_q99')
RAW_HASH = 'c953a834947844fadd96daaa6860e862fb16dc8b4952bf77c2456569e7c1bcd2'
RELEASE = 'research/archive/v0.5/release_manifest.json'
RELEASE_HASH = '2293997285ec80c2c15e4fe0428e8ad5d6b5729192ab6cb83827b07c0797883f'
BLUE, PURPLE, ORANGE = '#16355A', '#8B7DB2', '#B44C31'


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def write_csv(path, rows):
    if not rows:
        raise ValueError('Refusing to write an empty results table')
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def committed_protocol(root, protocol):
    """Require the exact on-disk protocol bytes to have a Git commit."""
    root, protocol = Path(root).resolve(), Path(protocol).resolve()
    if not protocol.is_file() or not protocol.is_relative_to(root):
        raise ValueError('A project-local committed protocol is required')
    relative = str(protocol.relative_to(root))
    commit = subprocess.check_output(['git', 'log', '-1', '--format=%H', '--', relative],
                                     cwd=root, text=True).strip()
    if len(commit) != 40:
        raise ValueError('Protocol has not been committed; empirical diagnostics are locked')
    content = subprocess.check_output(['git', 'show', f'{commit}:{relative}'], cwd=root)
    if content != protocol.read_bytes():
        raise ValueError('Protocol has uncommitted changes; diagnostics are locked')
    return {'path': relative, 'sha256': file_hash(protocol), 'commit': commit}


def verify_inputs(root, protocol, include_calibration=True):
    root = Path(root).resolve()
    protocol_record = committed_protocol(root, protocol)
    if file_hash(root / RELEASE) != RELEASE_HASH:
        raise ValueError('Archived scientific release was altered')
    previous = read_json(root / RELEASE)
    pinned = {**previous['source_sha256'], **previous['artifact_sha256']}
    names = ['results/extension-v04/runs.csv', 'results/extension-v04/manifest.json',
             'results/extension-v04/calibration_audit.json', 'src/volmemory/metrics.py']
    if include_calibration:
        names += ['results/calibration-ensemble-v05/runs.csv',
                  'results/calibration-ensemble-v05/manifest.json',
                  'configs/calibration_ensemble_v05.json', 'src/volmemory/data.py']
    hashes = {RELEASE: RELEASE_HASH}
    for name in names:
        observed = file_hash(root / name)
        if name not in pinned or observed != pinned[name]:
            raise ValueError('Frozen input differs from archived release: ' + name)
        hashes[name] = observed
    raw = root / 'data/raw/sp500.csv'
    if include_calibration:
        metadata = read_json(root / 'data/raw/sp500.metadata.json')
        if file_hash(raw) != RAW_HASH or metadata['sha256'] != RAW_HASH:
            raise ValueError('Raw historical CSV hash mismatch')
        hashes['data/raw/sp500.csv'] = RAW_HASH
        hashes['data/raw/sp500.metadata.json'] = file_hash(raw.with_suffix('.metadata.json'))
    return {'protocol': protocol_record, 'input_sha256': hashes}


def select_baseline_rows(rows, base_config, window=20, expected_repetitions=500):
    """Select an entire declared ensemble, rejecting missing or duplicate rows."""
    selected = [r for r in rows if r.get('block') == 'replication'
                and r.get('scenario') == 'baseline' and float(r['exposure']) == 1.
                and int(r['window']) == window]
    if len(selected) != expected_repetitions:
        raise ValueError(f'Incomplete baseline ensemble: {len(selected)} != {expected_repetitions}')
    by_rep = {}
    config = dict(base_config, window=window)
    for row in selected:
        rep = int(row['replication'])
        if rep in by_rep or not 0 <= rep < expected_repetitions:
            raise ValueError('Duplicate or unplanned baseline replication')
        expected_id = f'replication-baseline-e1.00-w{window:03d}-r{rep:04d}'
        if row['run_id'] != expected_id or int(row['seed']) != 900020000 + rep:
            raise ValueError('Baseline identifier/seed mismatch')
        if row['config_sha256'] != json_hash(config):
            raise ValueError('Baseline configuration mismatch')
        if row['status'] != 'ok' or row.get('error', '').strip():
            raise ValueError('Failed baseline run; dropping rows is forbidden')
        by_rep[rep] = row
    return [by_rep[i] for i in range(expected_repetitions)]


def select_candidate_rows(rows, design):
    selected = [r for r in rows if r.get('stage') == 'validation']
    if len(selected) != 400 or list(design['candidate_ids']) != list(IDS):
        raise ValueError('Expected the complete frozen ten-by-forty validation ensemble')
    by_key = {}
    for row in selected:
        candidate, rep = int(row['candidate_id']), int(row['replication'])
        key = (candidate, rep)
        if candidate not in IDS or not 0 <= rep < 40 or key in by_key:
            raise ValueError('Duplicate or unplanned candidate validation row')
        config = dict(design['base_config'], **design['candidate_parameters'][str(candidate)],
                      steps=2009, window=20, exposure=1.)
        if row['config_sha256'] != json_hash(config):
            raise ValueError('Candidate configuration mismatch')
        if (row['run_id'] != f'validation-c{candidate:02d}-w020-r{rep:03d}'
                or int(row['seed']) != 940100000 + rep or int(row['window']) != 20
                or float(row['exposure']) != 1.):
            raise ValueError('Candidate validation coordinate mismatch')
        if row['status'] != 'ok' or row.get('error', '').strip():
            raise ValueError('Failed candidate run; dropping rows is forbidden')
        by_key[key] = row
    return {candidate: [by_key[candidate, rep] for rep in range(40)] for candidate in IDS}


def finite_returns(values, minimum=62):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or len(array) < minimum or not np.isfinite(array).all():
        raise ValueError('Expected a finite one-dimensional return series of adequate length')
    return array


def acf_profile(values, max_lag=60):
    """Full-sample mean and denominator, matching existing metric convention."""
    if isinstance(max_lag, bool) or int(max_lag) != max_lag or max_lag < 1:
        raise ValueError('max_lag must be a positive integer')
    array = finite_returns(values, int(max_lag) + 2)
    centered = array - np.mean(array)
    denominator = np.dot(centered, centered)
    if denominator <= 0:
        raise ValueError('ACF is undefined for a constant return series')
    return np.array([np.dot(centered[:-lag], centered[lag:]) / denominator
                     for lag in range(1, int(max_lag) + 1)])


def standardized_abs_quantiles(values, probabilities=TAIL_PROBABILITIES):
    array = finite_returns(values, 3)
    sd = np.std(array, ddof=1)
    if sd <= 0:
        raise ValueError('Standardized tails are undefined for a constant series')
    probabilities = np.asarray(probabilities, float)
    if probabilities.ndim != 1 or not np.isfinite(probabilities).all() or np.any((probabilities <= 0) | (probabilities >= 1)):
        raise ValueError('Finite probabilities strictly between zero and one required')
    normalized = (array - np.mean(array)) / sd
    return np.quantile(np.abs(normalized), probabilities, method='linear')


def scalar_diagnostics(values):
    array = finite_returns(values)
    moments = return_metrics(array)
    # Independent scalar arithmetic checks catch denominator/annualization drift.
    mean = math.fsum(map(float, array)) / len(array)
    sd = math.sqrt(math.fsum((float(x) - mean) ** 2 for x in array) / (len(array) - 1))
    if not np.isclose(moments['realized_volatility'], sd * math.sqrt(252), atol=2e-12, rtol=2e-10):
        raise ArithmeticError('Annualized volatility fails independent scalar check')
    raw_acf, absolute_acf = acf_profile(array), acf_profile(np.abs(array))
    if not np.isclose(moments['return_acf_1'], raw_acf[0], atol=2e-12, rtol=2e-10):
        raise ArithmeticError('Raw ACF profile does not recover the saved scalar')
    if not np.isclose(moments['abs_acf_1_5'], absolute_acf[:5].mean(), atol=2e-12, rtol=2e-10):
        raise ArithmeticError('Absolute ACF profile does not recover the saved scalar')
    absolute = np.abs(array)
    q99 = float(np.quantile(absolute, .99, method='linear'))
    tails = standardized_abs_quantiles(array)
    moments.update(tail_q99=q99, tail_expected_shortfall_99=float(absolute[absolute >= q99].mean()),
                   standardized_abs_q90=float(tails[0]), standardized_abs_q95=float(tails[1]),
                   standardized_abs_q975=float(tails[2]), standardized_abs_q99=float(tails[3]),
                   n_tail_exceedances=int(np.count_nonzero(absolute >= q99)))
    return moments, raw_acf, absolute_acf


def load_saved_returns(folder, row, expected_length):
    """Verify hash, dimensions, price identity and all return-based saved metrics."""
    folder = Path(folder).resolve()
    path = (folder / row['trajectory_file']).resolve()
    if not path.is_relative_to(folder) or file_hash(path) != row['trajectory_sha256']:
        raise ValueError('Saved trajectory path/hash mismatch: ' + row['run_id'])
    with np.load(path, allow_pickle=False) as archive:
        returns = np.asarray(archive['log_returns'], float).copy()
        prices = np.asarray(archive['prices'], float)
    finite_returns(returns)
    if len(returns) != expected_length or prices.shape != (expected_length + 1,):
        raise ValueError('Unexpected saved path length: ' + row['run_id'])
    if not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError('Invalid saved prices')
    error = float(np.max(np.abs(np.diff(np.log(prices)) - returns)))
    if error > 2e-12:
        raise ArithmeticError('Price/return identity failed')
    observed, _, _ = scalar_diagnostics(returns)
    for key in (*MOMENTS, 'tail_q99', 'tail_expected_shortfall_99'):
        if not np.isclose(observed[key], float(row[key]), atol=2e-12, rtol=2e-10):
            raise ArithmeticError('Saved metric mismatch: ' + row['run_id'] + '/' + key)
    return returns, error


def summary(values, quantiles=(.025, .975)):
    array = np.asarray(values, float)
    if array.ndim != 1 or len(array) < 2 or not np.isfinite(array).all():
        raise ValueError('Complete finite per-path observations required')
    if not 0 < quantiles[0] < .5 < quantiles[1] < 1:
        raise ValueError('Central range probabilities must straddle the median')
    lower, upper = np.quantile(array, quantiles, method='linear')
    mean, sd = float(array.mean()), float(array.std(ddof=1))
    mcse = sd / np.sqrt(len(array))
    half = float(stats.t.ppf(.975, len(array) - 1)) * mcse
    return {'n': len(array), 'mean': mean, 'median': float(np.median(array)),
            'individual_range': [float(lower), float(upper)],
            'range_probability': float(quantiles[1] - quantiles[0]),
            'range_quantiles': list(quantiles), 'quantile_method': 'linear',
            'sd_across_paths': sd, 'mcse_mean': float(mcse),
            'mean_ci95_descriptive': [mean - half, mean + half]}


def configure_plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.titlesize': 13, 'axes.labelsize': 11,
                         'figure.titlesize': 16, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.dpi': 180})
    return plt


def save_figure(fig, folder, name):
    for suffix in ('pdf', 'png'):
        fig.savefig(Path(folder) / f'{name}.{suffix}', bbox_inches='tight', facecolor='white')


def plot_results(out, groups, actual, summaries, empirical_bootstrap):
    plt = configure_plotting()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), sharex=True)
    for row_i, kind in enumerate(('acf_returns', 'acf_absolute_returns')):
        all_y = []
        for col, period in enumerate(PERIODS):
            array = np.stack(groups[('baseline500', 50, period)][kind])
            low, median, high = np.quantile(array, [.025, .5, .975], axis=0, method='linear')
            axis = axes[row_i, col]
            axis.fill_between(LAGS, low, high, color=BLUE, alpha=.14, label='95% модельных историй, точечно')
            axis.plot(LAGS, median, color=BLUE, lw=1.8, label='Медиана модели')
            axis.plot(LAGS, actual[period][kind], color=ORANGE, lw=1.8, label='Историческая оценка')
            axis.axhline(0, color='#777777', lw=.8, ls='--')
            axis.grid(alpha=.18)
            axis.set_title(PERIOD_LABELS[period])
            axis.set_xlabel('Лаг, торговые дни')
            axis.set_ylabel('ACF(r)' if row_i == 0 else 'ACF(|r|)')
            all_y.extend([*low, *high, *actual[period][kind], 0.])
        span = max(all_y) - min(all_y)
        for axis in axes[row_i]:
            axis.set_ylim(min(all_y) - .07 * span, max(all_y) + .09 * span)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(.5, .075), frameon=False)
    fig.suptitle('Автокорреляция доходностей и их абсолютных значений')
    fig.text(.5, .018, '500 сохранённых baseline-путей; w=20, e=1; одинаковая длина с историей.\n'
             'Полоса описывает отдельные модельные истории: не CI среднего и не совместная полоса. Периоды уже просмотрены.',
             ha='center', fontsize=9.5)
    fig.tight_layout(rect=(0, .13, 1, .95))
    save_figure(fig, out, 'acf_same_horizon')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.7), sharey=True)
    keys = SCALARS[-4:]
    x = np.arange(4)
    for axis, period in zip(axes, PERIODS):
        s = summaries['baseline500']['50'][period]['moments']
        med = np.array([s[k]['median'] for k in keys])
        low = np.array([s[k]['individual_range'][0] for k in keys])
        high = np.array([s[k]['individual_range'][1] for k in keys])
        axis.errorbar(x - .08, med, yerr=np.stack((med - low, high - med)), fmt='o',
                      color=BLUE, capsize=5, label='Модель: медиана и 95% историй')
        axis.plot(x + .08, [actual[period]['moments'][k] for k in keys], 'o-',
                  color=ORANGE, label='Исторические квантили')
        axis.plot(x, stats.norm.ppf((1 + TAIL_PROBABILITIES) / 2), '--',
                  color='#777777', label='Стандартное нормальное распределение')
        axis.set_xticks(x, ['90%', '95%', '97,5%', '99%'])
        axis.set_xlabel('Уровень квантиля |z|')
        axis.set_title(PERIOD_LABELS[period])
        axis.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Квантиль |z|, единиц собственного SD')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=1, bbox_to_anchor=(.5, .075), frameon=False)
    fig.suptitle('Хвосты после удаления различий в масштабе')
    fig.text(.5, .015, 'z=(r−среднее)/выборочный SD отдельно для каждой истории; 500 baseline-путей.\n'
             'Точечные диапазоны отдельных историй, без нового теста или оценки параметров.', ha='center', fontsize=9.5)
    fig.tight_layout(rect=(0, .27, 1, .94))
    save_figure(fig, out, 'standardized_tails')
    plt.close(fig)

    titles = ['Годовая волатильность, %', 'Эксцесс', 'Средняя ACF(|r|), лаги 1–5', 'ACF(r), лаг 1']
    fig, axes = plt.subplots(4, 2, figsize=(13, 12), sharex='row')
    for j, key in enumerate(MOMENTS):
        multiplier = 100 if key == 'realized_volatility' else 1
        for col, period in enumerate(PERIODS):
            axis = axes[j, col]
            estimate = actual[period]['moments'][key] * multiplier
            blocks = empirical_bootstrap['periods']['later' if period == 'late' else 'train']['bootstrap_by_block_length']
            for b, entry in enumerate(blocks):
                lower, upper = np.array(entry['intervals'][key]) * multiplier
                axis.plot([lower, upper], [b, b], color=ORANGE, lw=2)
                axis.plot(estimate, b, 'o', color=ORANGE, ms=4)
            s = summaries['baseline500']['50'][period]['moments'][key]
            lower, upper = np.array(s['individual_range']) * multiplier
            axis.plot([lower, upper], [3, 3], color=BLUE, lw=5, alpha=.35)
            axis.plot(s['median'] * multiplier, 3, 'o', color=BLUE, ms=5)
            lower, upper = np.array(s['mean_ci95_descriptive']) * multiplier
            axis.plot([lower, upper], [4, 4], color=BLUE, lw=2)
            axis.plot(s['mean'] * multiplier, 4, 's', color=BLUE, ms=4)
            axis.set_yticks(range(5), ['История: B10', 'История: B20', 'История: B60', 'Модель: 95% путей', 'Модель: CI среднего'])
            axis.invert_yaxis()
            axis.grid(axis='x', alpha=.2)
            axis.set_title(titles[j] + ' · ' + ('2017–2022' if period == 'train' else '2023–2025'))
    fig.suptitle('Три разных вида неопределённости')
    fig.text(.5, .01, 'История: прежние 95% процентильные circular-bootstrap интервалы, 2000 повторов на длину блока.\n'
             'Модель: 95% отдельных префиксов и t-CI среднего при N=500; одна шкала в строке. Все интервалы описательные.',
             ha='center', fontsize=9.5)
    fig.tight_layout(rect=(0, .065, 1, .97))
    save_figure(fig, out, 'moments_uncertainty')
    plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(13.5, 12))
    for j, key in enumerate(MOMENTS):
        multiplier = 100 if key == 'realized_volatility' else 1
        limits = []
        for col, period in enumerate(PERIODS):
            axis = axes[j, col]
            for i, candidate in enumerate(IDS):
                values = np.array([r[key] for r in groups[('candidate40', candidate, period)]['moments']]) * multiplier
                offset = (np.arange(40) % 8 - 3.5) * .042
                axis.scatter(i + offset, values, s=9, alpha=.4, color=PURPLE, linewidths=0)
                lo, med, hi = np.quantile(values, [.1, .5, .9], method='linear')
                axis.plot([i, i], [lo, hi], color=BLUE, lw=2)
                axis.plot(i, med, '_', color=BLUE, ms=9)
                limits.extend(values)
            observed = actual[period]['moments'][key] * multiplier
            axis.axhline(observed, color=ORANGE, ls='--', lw=1.5)
            limits.append(observed)
            axis.set_xticks(range(10), [str(c) for c in IDS])
            axis.set_xlabel('Исходный ID кандидата (порядок не меняется)')
            axis.set_title(titles[j] + ' · ' + ('2017–2022' if period == 'train' else '2023–2025'))
            axis.grid(axis='y', alpha=.15)
        span = max(limits) - min(limits)
        for axis in axes[j]:
            axis.set_ylim(min(limits) - .05 * span, max(limits) + .08 * span)
    fig.suptitle('Все десять калибровок, без повторного отбора')
    fig.text(.5, .009, 'Каждая точка — одна из 40 validation-историй; черта — медиана и центральные 80% (q10–q90).\n'
             'Пунктир — историческая оценка. Общие seeds связывают кандидатов; поздний префикс зависим от полного.',
             ha='center', fontsize=9.5)
    fig.tight_layout(rect=(0, .065, 1, .97))
    save_figure(fig, out, 'all_candidates')
    plt.close(fig)


def build_diagnostics(root, protocol, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError('Refusing to replace existing diagnostic output; choose a fresh --out')
    provenance = verify_inputs(root, protocol)
    extension = read_json(root / 'results/extension-v04/manifest.json')['specification']['design']
    calibration = read_json(root / 'configs/calibration_ensemble_v05.json')
    if extension['base_config'] != calibration['base_config']:
        raise ValueError('The baseline configurations differ across saved ensembles')
    baseline = select_baseline_rows(read_rows(root / 'results/extension-v04/runs.csv'), extension['base_config'])
    candidates = select_candidate_rows(read_rows(root / 'results/calibration-ensemble-v05/runs.csv'), calibration)
    data = split_sp500(read_sp500(root / 'data/raw/sp500.csv'))
    actual, empirical_rows, empirical_acf_rows = {}, [], []
    for period, length in PERIODS.items():
        values = data['train' if period == 'train' else 'validation']['log_return'].dropna().to_numpy()
        if len(values) != length:
            raise ValueError('Historical period length changed')
        scalar, acf_r, acf_abs = scalar_diagnostics(values)
        actual[period] = {'n': length, 'moments': scalar, 'acf_returns': acf_r.tolist(),
                          'acf_absolute_returns': acf_abs.tolist()}
        empirical_rows.append({'period': period, 'n': length, **scalar})
        for lag, r, a in zip(LAGS, acf_r, acf_abs):
            empirical_acf_rows.append({'period': period, 'lag': int(lag), 'acf_returns': float(r), 'acf_absolute_returns': float(a)})
    groups, path_rows, acf_rows, path_manifest = {}, [], [], []
    maximum_price_error = 0.
    ensembles = [('baseline500', 50, baseline, root / 'results/extension-v04', 2000)]
    ensembles += [('candidate40', candidate, candidates[candidate], root / 'results/calibration-ensemble-v05', 1509) for candidate in IDS]
    for label, candidate, rows, folder, full_length in ensembles:
        for period in PERIODS:
            groups[(label, candidate, period)] = {'moments': [], 'acf_returns': [], 'acf_absolute_returns': []}
        for row in rows:
            full, price_error = load_saved_returns(folder, row, full_length)
            maximum_price_error = max(maximum_price_error, price_error)
            path_manifest.append({'ensemble': label, 'candidate_id': candidate, 'replication': int(row['replication']),
                                  'seed': int(row['seed']), 'run_id': row['run_id'],
                                  'trajectory_file': str((folder / row['trajectory_file']).relative_to(root)),
                                  'trajectory_sha256': row['trajectory_sha256'], 'post_burn_returns': full_length})
            for period, length in PERIODS.items():
                scalar, raw_acf, absolute_acf = scalar_diagnostics(full[:length])
                key = (label, candidate, period)
                groups[key]['moments'].append(scalar)
                groups[key]['acf_returns'].append(raw_acf)
                groups[key]['acf_absolute_returns'].append(absolute_acf)
                identity = {'ensemble': label, 'candidate_id': candidate, 'period': period,
                            'replication': int(row['replication']), 'seed': int(row['seed']), 'n_returns': length}
                path_rows.append({**identity, **scalar})
                for kind, profile in [('acf_returns', raw_acf), ('acf_absolute_returns', absolute_acf)]:
                    acf_rows.append({**identity, 'metric': kind, **{f'lag_{lag:02d}': float(value) for lag, value in zip(LAGS, profile)}})
    summaries, profile_rows = {'baseline500': {}, 'candidate40': {}}, []
    for (ensemble, candidate, period), records in groups.items():
        probabilities = (.025, .975) if ensemble == 'baseline500' else (.1, .9)
        values = {key: summary([r[key] for r in records['moments']], probabilities) for key in SCALARS}
        profiles = {}
        for kind in ('acf_returns', 'acf_absolute_returns'):
            array = np.stack(records[kind])
            profiles[kind] = []
            for j, lag in enumerate(LAGS):
                s = summary(array[:, j], probabilities)
                profiles[kind].append(s)
                profile_rows.append({'ensemble': ensemble, 'candidate_id': candidate, 'period': period,
                                     'metric': kind, 'lag': int(lag), 'n': s['n'], 'median': s['median'],
                                     'lower_individual': s['individual_range'][0], 'upper_individual': s['individual_range'][1],
                                     'range_probability': s['range_probability']})
        summaries[ensemble].setdefault(str(candidate), {})[period] = {'moments': values, 'profiles': profiles}
    old_bootstrap = read_json(root / 'results/extension-v04/calibration_audit.json')['empirical_targets']
    # The archived keys are preserved, and all old observed scalar moments
    # must match the independent current extraction before plotting intervals.
    for period in PERIODS:
        archived_period = 'later' if period == 'late' else 'train'
        old = old_bootstrap['periods'][archived_period]
        if old['return_count'] != PERIODS[period]:
            raise ValueError('Archived empirical bootstrap horizon mismatch')
        for key in MOMENTS:
            if not np.isclose(old['observed_moments'][key], actual[period]['moments'][key], atol=2e-12, rtol=2e-10):
                raise ValueError('Archived empirical bootstrap point estimate mismatch')
    provenance['input_sha256']['scripts/diagnose_adequacy_v07.py'] = file_hash(__file__)
    provenance['input_sha256']['src/volmemory/metrics.py'] = file_hash(root / 'src/volmemory/metrics.py')
    provenance['input_sha256']['src/volmemory/data.py'] = file_hash(root / 'src/volmemory/data.py')
    import scipy
    provenance['environment'] = {'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__}
    output = {'schema_version': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'status': 'complete',
              'scope': 'Fixed descriptive diagnostics of reused paths; no market run, refitting, new hypothesis test or selection.',
              'counts': {'baseline_paths': 500, 'candidate_paths': 400, 'candidate_seed_blocks': 40,
                         'prefixes_per_path': 2, 'independent_baseline_replications': 500},
              'configuration': {'baseline_candidate_id': 50, 'window': 20, 'exposure': 1.,
                                'discarded_burn_in_already_in_saved_paths': 500, 'period_lengths': PERIODS,
                                'lags': LAGS.tolist(), 'standardized_tail_probabilities': TAIL_PROBABILITIES.tolist(),
                                'baseline_individual_quantiles': [.025, .975], 'candidate_individual_quantiles': [.1, .9]},
              'provenance': provenance, 'empirical': actual, 'model': summaries,
              'empirical_bootstrap_reused': old_bootstrap,
              'technical': {'saved_paths_checked': len(path_manifest), 'full_length_scalar_checks': len(path_manifest) * 6,
                            'maximum_price_return_error': maximum_price_error, 'missing_or_failed_paths_dropped': 0},
              'limitations': ['Historical periods and old paths have already been viewed; this is a follow-up analysis.',
                             'Individual-path ranges are pointwise, conditional on the fixed calibration; no simultaneous or real-market prediction guarantee.',
                             'Mean intervals describe simulation Monte Carlo error, not parameter uncertainty.',
                             'The late prefix is dependent on its full path; ten candidates share 40 seed blocks.',
                             'No p-value, model pass/fail criterion, re-estimation, or preferred candidate is added.',
                             'Old circular-bootstrap intervals are reused only for four scalar moments, never as ACF curve bands.',
                             'Absolute-return tail summaries pool both signs and are not downside expected shortfall.']}
    if out.exists():
        raise FileExistsError('Refusing to replace existing diagnostic output; choose a fresh --out')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.adequacy-v07-', dir=out.parent) as temp:
        temp = Path(temp)
        tail_rows = []
        for period in PERIODS:
            for key in ('tail_q99', 'tail_expected_shortfall_99'):
                s = summaries['baseline500']['50'][period]['moments'][key]
                tail_rows.append({'period': period, 'metric': key, 'unit': 'percent absolute daily log return',
                                  'observed': 100 * actual[period]['moments'][key], 'n_model_paths': 500,
                                  'model_median': 100 * s['median'], 'model_mean': 100 * s['mean'],
                                  'lower_individual_95': 100 * s['individual_range'][0],
                                  'upper_individual_95': 100 * s['individual_range'][1]})
        for name, table in [('per_path_moments.csv', path_rows), ('per_path_acf.csv', acf_rows),
                            ('paths_manifest.csv', path_manifest), ('profile_summary.csv', profile_rows),
                            ('empirical_moments.csv', empirical_rows), ('empirical_acf.csv', empirical_acf_rows),
                            ('raw_tail_summary_percent.csv', tail_rows)]:
            write_csv(temp / name, table)
        plot_results(temp, groups, actual, summaries, old_bootstrap)
        snapshots = temp / 'source_snapshots'
        snapshots.mkdir()
        shutil.copy2(__file__, snapshots / Path(__file__).name)
        output['source_snapshots'] = {'scripts/diagnose_adequacy_v07.py': 'source_snapshots/diagnose_adequacy_v07.py'}
        output['artifact_sha256'] = {str(p.relative_to(temp)): file_hash(p) for p in sorted(temp.rglob('*')) if p.is_file()}
        write_json(temp / 'analysis.json', output)
        os.replace(temp, out)
    return output


def replot_saved(out):
    """Layout-only revision from published CSVs, preserving calculation bytes.

    Saved inputs and their hashes must be intact. No raw NPZ, empirical series,
    recalibration, bootstrap or new model-moment calculation is performed.
    """
    out = Path(out).resolve()
    result = read_json(out / 'analysis.json')
    for relative, expected in result['artifact_sha256'].items():
        if file_hash(out / relative) != expected:
            raise ValueError('Published artifact changed before layout revision: ' + relative)
    groups = {}
    for row in read_rows(out / 'per_path_moments.csv'):
        key = (row['ensemble'], int(row['candidate_id']), row['period'])
        groups.setdefault(key, {'moments': [], 'acf_returns': [], 'acf_absolute_returns': []})
        groups[key]['moments'].append({k: float(row[k]) for k in SCALARS})
    for row in read_rows(out / 'per_path_acf.csv'):
        key = (row['ensemble'], int(row['candidate_id']), row['period'])
        groups[key][row['metric']].append(np.array([float(row[f'lag_{lag:02d}']) for lag in LAGS]))
    plot_results(out, groups, result['empirical'], result['model'], result['empirical_bootstrap_reused'])
    snapshot = out / 'source_snapshots' / 'plot_revision.py'
    shutil.copy2(__file__, snapshot)
    result['plot_revision'] = {'created_at_utc': datetime.now(timezone.utc).isoformat(),
                               'source_snapshot': str(snapshot.relative_to(out)), 'source_sha256': file_hash(snapshot),
                               'reason': 'Shared x limits for paired-period scalar panels, explicit interval labels, neutral ACF title and Russian quantile-label correction; no numerical results changed.'}
    for path in out.rglob('*'):
        if path.is_file() and path.name != 'analysis.json':
            result['artifact_sha256'][str(path.relative_to(out))] = file_hash(path)
    write_json(out / 'analysis.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'research/precision-protocol-v07.md')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/adequacy-v07')
    parser.add_argument('--replot', action='store_true', help='Revise only figure layout from verified saved diagnostic CSVs')
    args = parser.parse_args(argv)
    result = replot_saved(args.out) if args.replot else build_diagnostics(args.project, args.protocol, args.out)
    print(json.dumps({'status': result['status'], 'counts': result['counts'], 'out': str(args.out)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
