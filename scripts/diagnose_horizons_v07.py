#!/usr/bin/env python3
"""Prespecified descriptive horizon check on the 500 original paired paths.

No market model is run. Old w10/w120 paths are reused, with non-overlapping
log-return sums at h=1,5,21 and a separate joint three-horizon max-|t| family.
See research/precision-protocol-v07.md. AI-assisted implementation, 2026-12-09.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import scipy

from diagnose_adequacy_v07 import (
    ROOT, BLUE, ORANGE, PURPLE, configure_plotting, file_hash, finite_returns,
    load_saved_returns, read_json, read_rows, save_figure, select_baseline_rows,
    verify_inputs, write_csv, write_json,
)

HORIZONS = (1, 5, 21)
BOOTSTRAP_REPETITIONS = 20_000
BOOTSTRAP_SEED = 970400001


def aggregate_returns(values, horizon):
    """Sum complete consecutive log-return blocks, never overlapping."""
    array = finite_returns(values, 3)
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError('Horizon must be a positive integer')
    count = len(array) // horizon
    if count < 2:
        raise ValueError('At least two complete blocks required for sample variance')
    return array[:count * horizon].reshape(count, horizon).sum(axis=1)


def horizon_volatility(values, horizon):
    sums = aggregate_returns(values, horizon)
    return float(np.std(sums, ddof=1) * np.sqrt(252. / horizon))


def matched_pairs(rows, base_config, expected_repetitions=500):
    short = select_baseline_rows(rows, base_config, 10, expected_repetitions)
    long = select_baseline_rows(rows, base_config, 120, expected_repetitions)
    pairs = []
    for left, right in zip(short, long):
        if (left['replication'], left['seed']) != (right['replication'], right['seed']):
            raise ValueError('Short/long paths do not form the same seed pair')
        pairs.append((left, right))
    return pairs


def paired_max_t(differences, repetitions=BOOTSTRAP_REPETITIONS, seed=BOOTSTRAP_SEED):
    """Centered, studentized, single-step bootstrap; shared rows across family.

    This is a finite Monte Carlo approximation for a descriptive follow-up,
    not an exact coverage claim or a new confirmatory test. Zero-variance
    nonconstant resamples fail explicitly rather than being silently dropped.
    """
    array = np.asarray(differences, float)
    if array.ndim != 2 or array.shape[0] < 3 or array.shape[1] < 1 or not np.isfinite(array).all():
        raise ValueError('A complete finite matrix of independent seed-pairs is required')
    if isinstance(repetitions, bool) or not isinstance(repetitions, (int, np.integer)) or repetitions < 1:
        raise ValueError('Positive integer bootstrap repetitions required')
    n = len(array)
    means = array.mean(axis=0)
    se = array.std(axis=0, ddof=1) / np.sqrt(n)
    constant = np.all(array == array[0], axis=0)
    if np.any((se == 0) & ~constant):
        raise ArithmeticError('Nonconstant column has zero floating-point standard error')
    active = ~constant
    maxima = np.zeros(repetitions)
    rng = np.random.Generator(np.random.PCG64(seed))
    for start in range(0, repetitions, 200):
        count = min(200, repetitions - start)
        indices = rng.integers(0, n, size=(count, n))
        if np.any(active):
            sample = array[indices][:, :, active]
            boot_se = sample.std(axis=1, ddof=1) / np.sqrt(n)
            if np.any(boot_se <= 0) or not np.isfinite(boot_se).all():
                raise ArithmeticError('Degenerate studentized draw; refusing silent bootstrap exclusion')
            t = (sample.mean(axis=1) - means[active]) / boot_se
            maxima[start:start + count] = np.abs(t).max(axis=1)
    critical = float(np.quantile(maxima, .95, method='higher'))
    half = critical * se
    result = {'n_seed_pairs': n, 'family_size': array.shape[1], 'repetitions': repetitions,
              'rng': 'numpy.random.Generator(PCG64)', 'seed': seed,
              'quantile_method': 'higher', 'studentization': 'resample standard error',
              'method': 'centered_studentized_single_step_max_absolute_t',
              'critical_value': critical, 'mean': means.tolist(), 'mcse': se.tolist(),
              'joint_ci95': np.stack((means - half, means + half), axis=1).tolist(),
              'constant_columns': constant.tolist(), 'invalid_draws_dropped': 0}
    return result, maxima


def plot_results(out, rows, estimates, bootstrap):
    plt = configure_plotting()
    positions = np.arange(3)
    effect = np.array(bootstrap['mean']) * 100
    interval = np.array(bootstrap['joint_ci95']) * 100
    fig, axis = plt.subplots(figsize=(11.4, 5.6))
    axis.errorbar(effect, positions, xerr=np.stack((effect - interval[:, 0], interval[:, 1] - effect)),
                  fmt='o', color=BLUE, ms=7, capsize=6, lw=2)
    axis.axvline(0, color='#777777', ls='--', lw=1)
    axis.set_yticks(positions, [f'h={h}: {2000 // h} сумм, отброшено {2000 % h}' for h in HORIZONS])
    axis.invert_yaxis()
    axis.set_xlabel('V(w=10) − V(w=120), п.п. годовой волатильности')
    axis.set_title('Знак дневного эффекта и горизонт измерения')
    axis.grid(axis='x', alpha=.2)
    for i, (mean, (lo, hi)) in enumerate(zip(effect, interval)):
        axis.annotate(f'{mean:.3f} [{lo:.3f}; {hi:.3f}]', (hi, i), xytext=(8, 0),
                      textcoords='offset points', va='center', fontsize=10)
    xmin, xmax = axis.get_xlim()
    axis.set_xlim(xmin, xmax + .48 * (xmax - xmin))
    fig.text(.5, .012, '500 прежних пар seeds; e=1; суммы неперекрывающихся log-доходностей; SD × √(252/h).\n'
             '95% max-|t| интервалы совместны для трёх горизонтов: B=20 000. Последующий описательный анализ; H1 не заменяется.',
             ha='center', fontsize=9.5)
    fig.tight_layout(rect=(0, .13, 1, 1))
    save_figure(fig, out, 'horizon_effect_joint')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.9))
    for window, color, shift in [(10, ORANGE, -.06), (120, BLUE, .06)]:
        paths = np.array([[r[f'vol_w{window}'] for r in rows if r['horizon'] == h] for h in HORIZONS]) * 100
        lo, med, hi = np.quantile(paths, [.025, .5, .975], axis=1, method='linear')
        axes[0].errorbar(positions + shift, med, yerr=np.stack((med - lo, hi - med)), fmt='o-',
                         capsize=4, color=color, label=f'w={window}: медиана и 95% путей')
    axes[0].set_ylabel('Годовая волатильность, %')
    axes[0].set_title('Разброс отдельных историй')
    axes[0].legend(frameon=False, fontsize=9)
    for i, h in enumerate(HORIZONS):
        values = np.array([r['difference'] for r in rows if r['horizon'] == h]) * 100
        offsets = (np.arange(500) % 17 - 8) * .014
        axes[1].scatter(i + offsets, values, s=8, color=PURPLE, alpha=.25, lw=0)
        axes[1].plot(i, np.median(values), '_', color=BLUE, ms=17, mew=2)
    axes[1].axhline(0, color='#777777', ls='--', lw=1)
    axes[1].set_ylabel('Парная разность V10−V120, п.п.')
    axes[1].set_title('Все 500 парных разностей; черта — медиана')
    for axis in axes:
        axis.set_xticks(positions, [str(h) for h in HORIZONS])
        axis.set_xlabel('Горизонт h, торговые дни')
        axis.grid(axis='y', alpha=.2)
    fig.text(.5, .012, 'Диапазон отдельных путей и распределение seed-эффектов не являются CI среднего.\n'
             'Прежние пути используются повторно; горизонты зависимы; хвосты и экстремумы сохранены.', ha='center', fontsize=9.5)
    fig.tight_layout(rect=(0, .11, 1, 1))
    save_figure(fig, out, 'horizon_path_distributions')
    plt.close(fig)


def build_diagnostics(root, protocol, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError('Refusing to replace existing output; choose a fresh --out')
    provenance = verify_inputs(root, protocol, include_calibration=False)
    folder = root / 'results/extension-v04'
    base = read_json(folder / 'manifest.json')['specification']['design']['base_config']
    pairs = matched_pairs(read_rows(folder / 'runs.csv'), base)
    records, paths = [], []
    maximum_price_error = maximum_daily_error = 0.
    differences = np.empty((500, 3))
    for rep, (short_row, long_row) in enumerate(pairs):
        values = {}
        for window, row in ((10, short_row), (120, long_row)):
            values[window], error = load_saved_returns(folder, row, 2000)
            maximum_price_error = max(maximum_price_error, error)
            paths.append({'replication': rep, 'seed': int(row['seed']), 'window': window, 'run_id': row['run_id'],
                          'trajectory_file': str((folder / row['trajectory_file']).relative_to(root)),
                          'trajectory_sha256': row['trajectory_sha256'], 'post_burn_returns': 2000})
        for j, horizon in enumerate(HORIZONS):
            a, b = [horizon_volatility(values[w], horizon) for w in (10, 120)]
            if horizon == 1:
                error = max(abs(a - float(short_row['realized_volatility'])), abs(b - float(long_row['realized_volatility'])))
                if error > 2e-12:
                    raise ArithmeticError('Daily horizon failed to recover archived volatility')
                maximum_daily_error = max(maximum_daily_error, error)
            differences[rep, j] = a - b
            records.append({'replication': rep, 'seed': int(short_row['seed']), 'horizon': horizon,
                            'post_burn_returns': 2000, 'nonoverlapping_sums': 2000 // horizon,
                            'trailing_returns_discarded': 2000 % horizon, 'vol_w10': a, 'vol_w120': b,
                            'difference': a - b, 'difference_percentage_points': 100 * (a - b)})
    bootstrap, maxima = paired_max_t(differences)
    estimates = []
    for j, horizon in enumerate(HORIZONS):
        rows = [r for r in records if r['horizon'] == horizon]
        lo, hi = bootstrap['joint_ci95'][j]
        estimates.append({'horizon': horizon, 'n_seed_pairs': 500, 'nonoverlapping_sums_per_path': 2000 // horizon,
                          'trailing_returns_discarded': 2000 % horizon,
                          'mean_vol_w10': float(np.mean([r['vol_w10'] for r in rows])),
                          'mean_vol_w120': float(np.mean([r['vol_w120'] for r in rows])),
                          'mean_difference': bootstrap['mean'][j], 'mcse': bootstrap['mcse'][j],
                          'lower_joint95': lo, 'upper_joint95': hi,
                          'mean_difference_pp': 100 * bootstrap['mean'][j],
                          'lower_joint95_pp': 100 * lo, 'upper_joint95_pp': 100 * hi})
    for path in ('scripts/diagnose_horizons_v07.py', 'scripts/diagnose_adequacy_v07.py', 'src/volmemory/metrics.py'):
        provenance['input_sha256'][path] = file_hash(root / path)
    provenance['environment'] = {'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__}
    result = {'schema_version': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'status': 'complete',
              'scope': 'Descriptive follow-up of old matched paths; original daily H1 is not replaced.',
              'configuration': {'horizons': list(HORIZONS), 'n_seed_pairs': 500, 'windows': [10, 120],
                                'exposure': 1., 'post_burn_returns': 2000, 'aggregation': 'nonoverlapping sums, trailing remainder discarded',
                                'annualization': 'sample sd of log-return sums * sqrt(252/h)',
                                'volatility_unit': 'fraction', 'effect_unit': 'fraction; explicitly suffixed _pp columns are percentage points'},
              'provenance': provenance, 'estimates': estimates, 'bootstrap': bootstrap,
              'technical': {'saved_paths_checked': len(paths), 'full_length_scalar_checks': len(paths) * 6,
                            'maximum_price_return_error': maximum_price_error, 'maximum_daily_volatility_error': maximum_daily_error,
                            'missing_or_failed_paths_dropped': 0},
              'limitations': ['Old viewed paths and a new descriptive estimand do not constitute fresh confirmatory evidence.',
                             'Three horizons share the same 500 seed-pairs; they are not 1500 independent observations.',
                             'Joint intervals apply only within this three-horizon family, conditional on the fixed model.',
                             'Aggregation tests measurement horizon, not numerical time-step convergence.',
                             'No multiplicity protection across this follow-up and any other family is claimed.',
                             'No p-values, selection, refitting, or replacement of original daily H1.']}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.horizons-v07-', dir=out.parent) as temp:
        temp = Path(temp)
        write_csv(temp / 'paired_horizon_values.csv', records)
        write_csv(temp / 'horizon_summary.csv', estimates)
        write_csv(temp / 'paths_manifest.csv', paths)
        np.savez_compressed(temp / 'bootstrap_max_t.npz', max_absolute_t=maxima)
        plot_results(temp, records, estimates, bootstrap)
        result['artifact_sha256'] = {p.name: file_hash(p) for p in sorted(temp.iterdir())}
        write_json(temp / 'analysis.json', result)
        os.replace(temp, out)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'research/precision-protocol-v07.md')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/horizons-v07')
    args = parser.parse_args(argv)
    result = build_diagnostics(args.project, args.protocol, args.out)
    print(json.dumps({'status': result['status'], 'estimates': result['estimates'], 'out': str(args.out)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
