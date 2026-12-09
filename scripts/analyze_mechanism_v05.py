#!/usr/bin/env python3
"""Frozen v0.5 seed-block inference; no market simulations run here.

Original AI-assisted implementation, OpenAI tools, 2026-12-09.
See research/mechanism-protocol-v05.md for estimands and limitations.
CSV + manifest suffice for inference; --audit-paths additionally verifies NPZ.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_mechanism_v05 as runner

D_NAMES = ('D00', 'D01', 'D10', 'D11')
C_NAMES = ('C_sigma', 'C_rho', 'C_interaction')
CONTRAST_MATRIX = np.array([[0., -1., 0., 1.],
                            [0., 0., -1., 1.],
                            [1., -1., -1., 1.]])


def build_blocks(rows, design):
    """Strictly match every frozen row; never silently drop failed blocks."""
    expected = {t['run_id']: t for t in runner.make_tasks(design)}
    if len(rows) != len(expected):
        raise ValueError(f'Incomplete design: {len(rows)} rows; {len(expected)} planned')
    actual = {}
    for row in rows:
        key = row.get('run_id')
        if key not in expected or key in actual:
            raise ValueError('Duplicate or unplanned run identifier')
        task = expected[key]
        for field in ('scenario', 'sigma_mode', 'rho_mode', 'config_sha256', 'task_sha256'):
            if str(row.get(field)) != str(task[field]):
                raise ValueError(f'Design mismatch: {key}/{field}')
        for field in ('replication', 'seed', 'window', 'a', 'b', 'hedge_impact_scale'):
            try:
                value = float(row[field])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'Invalid design coordinate {key}/{field}') from exc
            if not np.isfinite(value) or value != task[field]:
                raise ValueError(f'Design coordinate mismatch: {key}/{field}')
        if row.get('status') != 'ok' or str(row.get('error', '')).strip():
            raise ValueError('Failed run retained: complete-case inference is forbidden')
        if row.get('block_control_status') != 'ok' or str(row.get('block_control_error', '')).strip():
            raise ValueError('A block control failed or is missing')
        for field in runner.METRICS + runner.DIAGNOSTIC_METRICS:
            if field not in row or not np.isfinite(float(row[field])):
                raise ValueError(f'Missing/nonfinite metric: {key}/{field}')
        for field in ('zero_impact_price_error', 'fixed_sigma_price_error', 'fixed_sigma_holdings_error',
                      'variance_identity_error', 'price_return_identity_error', 'stage_return_identity_error',
                      'hedge_inventory_identity_error', 'telescoping_error'):
            value = float(row[field])
            if not np.isfinite(value) or not 0 <= value <= 2e-12:
                raise ValueError(f'Failed recorded identity/control: {key}/{field}')
        actual[key] = row
    for rep in range(design['repetitions']):
        hashes = {str(r.get('random_tape_sha256', '')) for r in rows if int(r['replication']) == rep}
        if len(hashes) != 1 or any(len(h) != 64 or any(c not in '0123456789abcdef' for c in h) for h in hashes):
            raise ValueError('Different/missing random innovation tapes within seed block')
    blocks = np.empty((design['repetitions'], 4))
    for rep in range(design['repetitions']):
        for k, name in enumerate(D_NAMES):
            a, b = int(name[1]), int(name[2])
            pair = [actual[runner.run_id(rep, f'factorial-a{a}b{b}', w)]
                    for w in design['windows']]
            blocks[rep, k] = float(pair[0]['realized_volatility']) - float(pair[1]['realized_volatility'])
    return blocks, blocks @ CONTRAST_MATRIX.T


def bootstrap_intervals(d_blocks, c_blocks, repetitions=20000, seed=930990001,
                        confidence=.95, chunk_size=250):
    """One common seed-block sample for all seven estimands on every draw.

    Studentized bootstrap-t, three-column max-|t| family. Constant observed
    columns are explicitly labelled degenerate; singular resampled SE in a
    nonconstant column is an error, never discarded or regularized.
    """
    d, c = np.asarray(d_blocks, float), np.asarray(c_blocks, float)
    if d.ndim != 2 or d.shape[1] != 4 or c.shape != (len(d), 3) or len(d) < 2:
        raise ValueError('Expected paired n-by-4 D and n-by-3 C arrays, n>=2')
    if not np.isfinite(d).all() or not np.isfinite(c).all():
        raise ValueError('Bootstrap requires finite complete seed blocks')
    if not np.allclose(c, d @ CONTRAST_MATRIX.T, rtol=1e-12, atol=1e-15):
        raise ValueError('Contrast matrix disagreement')
    if isinstance(repetitions, bool) or int(repetitions) != repetitions or repetitions < 2:
        raise ValueError('At least two bootstrap repetitions required')
    if not 0 < confidence < 1 or chunk_size < 1:
        raise ValueError('Invalid confidence or chunk size')
    n = len(d)
    values = np.column_stack((d, c))
    means = values.mean(axis=0)
    se = values.std(axis=0, ddof=1) / np.sqrt(n)
    constant = np.all(values == values[0], axis=0)
    se[constant] = 0.
    if ((se <= 0) & ~constant).any():
        raise ArithmeticError('Numerically zero SE for nonconstant observed column')
    rng = np.random.Generator(np.random.PCG64(seed))
    t_statistics = np.zeros((int(repetitions), 7))
    for begin in range(0, int(repetitions), int(chunk_size)):
        size = min(int(chunk_size), int(repetitions) - begin)
        indices = rng.integers(0, n, size=(size, n))
        sampled = values[indices]
        sample_se = sampled.std(axis=1, ddof=1) / np.sqrt(n)
        varying = ~constant
        if (sample_se[:, varying] <= 0).any() or not np.isfinite(sample_se).all():
            raise ArithmeticError('Singular/nonfinite bootstrap SE; no draws dropped')
        t_statistics[begin:begin + size, varying] = (
            sampled.mean(axis=1)[:, varying] - means[varying]
        ) / sample_se[:, varying]
    if not np.isfinite(t_statistics).all():
        raise ArithmeticError('Nonfinite studentized bootstrap statistic')
    max_t = np.max(np.abs(t_statistics[:, 4:]), axis=1)
    critical = float(np.quantile(max_t, confidence, method='higher'))
    alpha = 1 - confidence
    output = {'n_seed_blocks': n, 'bootstrap_repetitions': int(repetitions),
              'bootstrap_seed': int(seed), 'bit_generator': 'PCG64',
              'confidence': confidence, 'quantile_method': 'higher',
              'simultaneous_critical_value': critical, 'family': list(C_NAMES),
              'singular_draws_dropped': 0, 'descriptive_D': {}, 'primary_C': {}}
    for k, name in enumerate(D_NAMES + C_NAMES):
        if k < 4:
            low_t, high_t = np.quantile(t_statistics[:, k], [alpha / 2, 1 - alpha / 2], method='higher')
            interval = [means[k] - high_t * se[k], means[k] - low_t * se[k]]
        else:
            interval = [means[k] - critical * se[k], means[k] + critical * se[k]]
        result = {'estimate': float(means[k]), 'standard_error': float(se[k]),
                  'interval': [float(x) for x in interval],
                  'estimate_percentage_points': float(100 * means[k]),
                  'interval_percentage_points': [float(100 * x) for x in interval],
                  'status': 'constant_observed_no_t_inference' if constant[k] else 'ok',
                  'interval_scope': 'pointwise_descriptive' if k < 4 else 'simultaneous_family_of_three',
                  'excludes_zero': None if constant[k] else bool(interval[0] > 0 or interval[1] < 0)}
        output['descriptive_D' if k < 4 else 'primary_C'][name] = result
    return output


def verify_manifest(manifest, design, rows):
    specification = manifest['specification']
    if specification['design'] != design or specification['design_sha256'] != runner.canonical_hash(design):
        raise ValueError('Manifest design hash mismatch')
    expected = runner.make_tasks(design)
    if specification['task_design_sha256'] != runner.canonical_hash(expected):
        raise ValueError('Manifest planned task hash mismatch')
    if specification['planned_runs'] != len(expected):
        raise ValueError('Manifest budget mismatch')
    # Current source hashes need not match a historical result: provenance is
    # retained in the manifest, while inputs and planned coordinates are checked.
    if len(rows) != specification['planned_runs']:
        raise ValueError('Manifest/CSV row count mismatch')


def audit_saved_paths(rows, design, folder):
    maximum = 0.
    controls = {}
    for row in rows:
        file = Path(folder) / row['trajectory_file']
        if not file.is_file() or runner.file_hash(file) != row['trajectory_sha256']:
            raise ValueError('Missing or changed trajectory: ' + row['run_id'])
        with np.load(file, allow_pickle=False) as data:
            metrics = runner.path_metrics(data, design['base_config'], float(row['hedge_impact_scale']))
            if row['scenario'] in ('donor', 'zero_impact', 'fixed_sigma'):
                controls[(int(row['replication']), row['scenario'], int(row['window']))] = {
                    'prices': data['prices'].copy(), 'dealer_holdings': data['dealer_holdings'].copy()}
        for name in runner.METRICS + runner.DIAGNOSTIC_METRICS:
            difference = abs(metrics[name] - float(row[name]))
            maximum = max(maximum, difference)
            if not np.isclose(metrics[name], float(row[name]), rtol=2e-10, atol=2e-12):
                raise ArithmeticError('Saved metric mismatch: ' + row['run_id'] + '/' + name)
    control_maximum = 0.
    for rep in range(design['repetitions']):
        donor, zero = controls[(rep, 'donor', 10)], controls[(rep, 'zero_impact', 120)]
        f10, f120 = controls[(rep, 'fixed_sigma', 10)], controls[(rep, 'fixed_sigma', 120)]
        errors = [float(np.max(np.abs(np.log(donor['prices']) - np.log(zero['prices'])))),
                  float(np.max(np.abs(np.log(f10['prices']) - np.log(f120['prices'])))),
                  float(np.max(np.abs(f10['dealer_holdings'] - f120['dealer_holdings'])))]
        control_maximum = max(control_maximum, *errors)
        if max(errors) > 2e-12:
            raise ArithmeticError('Saved-path cross-window control failed')
    return {'paths_checked': len(rows), 'maximum_metric_absolute_difference': maximum,
            'control_seed_blocks_checked': design['repetitions'],
            'maximum_cross_window_control_error': control_maximum}


def make_figure(result, target):
    cache = Path(tempfile.gettempdir()) / 'volmemory-matplotlib-cache'
    cache.mkdir(exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(cache))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 7.3), constrained_layout=True)
    labels_d = ['D00: sigma donor / rho donor', 'D01: sigma donor / rho own',
                'D10: sigma own / rho donor', 'D11: sigma own / rho own']
    labels_c = ['C_sigma = D11 − D01', 'C_rho = D11 − D10',
                'Interaction = D11 − D10 − D01 + D00']
    for axis, names, estimates, labels, title, color in (
        (axes[0], D_NAMES, result['descriptive_D'], labels_d,
         'Четыре эффекта окна: отдельные описательные 95% интервалы', '#286ea7'),
        (axes[1], C_NAMES, result['primary_C'], labels_c,
         'Три контраста: одновременные 95% интервалы общего семейства', '#a9463b')):
        for i, name in enumerate(names):
            value = estimates[name]
            lo, hi = value['interval_percentage_points']
            axis.plot([lo, hi], [i, i], color=color, linewidth=2.2)
            axis.scatter(value['estimate_percentage_points'], i, color=color, s=35, zorder=3)
        axis.set_yticks(range(len(names)), labels)
        axis.invert_yaxis()
        axis.axvline(0, color='#888888', linewidth=.9, linestyle='--')
        axis.grid(axis='x', color='#dddddd', linewidth=.6)
        axis.set_xlabel('Разность годовой волатильности, процентные пункты')
        axis.set_title(title, fontsize=11, loc='left', pad=12)
        for side in ('top', 'right', 'left'):
            axis.spines[side].set_visible(False)
    fig.suptitle('Окно 10 дней минус окно 120 дней', fontsize=15)
    fig.supxlabel('own: собственная история; donor: общая история без влияния хеджа на цену.\n'
                  'Контрасты условны относительно модели; это не аддитивные доли причинности.', fontsize=9)
    fig.savefig(target / 'mechanism_contrasts.png', dpi=220)
    fig.savefig(target / 'mechanism_contrasts.pdf')
    plt.close(fig)
    caption = ('Эффект окна D_ab = E[V(10,a,b)−V(120,a,b)], a относится к dealer sigma, '
               'b — к корреляции шумовых заявок; 1=own, 0=donor. Верхняя панель: четыре '
               'отдельных описательных studentized-bootstrap 95% интервала без общей гарантии. '
               'Нижняя: одновременные max-|t| интервалы ровно трёх заранее заданных контрастов. '
               f'{result["n_seed_blocks"]} независимых seed blocks; '
               f'{result["bootstrap_repetitions"]} общих блоковых перевыборок. '
               'Единицы — процентные пункты годовой волатильности. Donor не реагирует на '
               'экспериментальную ветвь; D00 сохраняет varying sigma и gamma/vanna.\n')
    (target / 'mechanism_contrasts_caption.txt').write_text(caption)


def analyze(folder, output=None, audit_paths=False):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    design = manifest['specification']['design']
    with (folder / 'runs.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    verify_manifest(manifest, design, rows)
    d, c = build_blocks(rows, design)
    bs = design['bootstrap']
    result = bootstrap_intervals(d, c, repetitions=bs['repetitions'], seed=bs['seed'], confidence=bs['confidence'])
    result.update(design_sha256=manifest['specification']['design_sha256'],
                  runs_csv_sha256=runner.file_hash(folder / 'runs.csv'),
                  analysis_script_sha256=runner.file_hash(__file__),
                  planned_runs=len(rows), failed_runs=0,
                  interpretation='Intervention contrasts conditional on this model, not additive causal shares. D00 is not pure gamma.')
    summary = {}
    for scenario in sorted({r['scenario'] for r in rows}):
        selected = [r for r in rows if r['scenario'] == scenario]
        for window in sorted({int(r['window']) for r in selected}):
            subset = [r for r in selected if int(r['window']) == window]
            summary[f'{scenario}-w{window}'] = {name: float(np.mean([float(r[name]) for r in subset]))
                                              for name in runner.METRICS + runner.DIAGNOSTIC_METRICS}
    result['descriptive_scenario_means'] = summary
    result['path_audit'] = audit_saved_paths(rows, design, folder) if audit_paths else {'performed': False}
    target = Path(output) if output else folder
    target.mkdir(parents=True, exist_ok=True)
    (target / 'analysis.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    with (target / 'seed_contrasts.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['replication', 'seed', *D_NAMES, *C_NAMES])
        for rep in range(len(d)):
            writer.writerow([rep, design['seed_base'] + rep, *d[rep], *c[rep]])
    make_figure(result, target)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'results/mechanism-v05')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--audit-paths', action='store_true')
    args = parser.parse_args()
    result = analyze(args.runs, args.out, args.audit_paths)
    for name, estimate in result['primary_C'].items():
        print(name, estimate['estimate_percentage_points'], estimate['interval_percentage_points'])


if __name__ == '__main__':
    main()
