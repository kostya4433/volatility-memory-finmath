#!/usr/bin/env python3
"""Analyze the complete fixed v0.7 precision ensemble; never simulate markets.

Every saved path and frozen input is checked before computing intervals. The
timing entry point reuses validation/output plumbing, with a separate family.
Original AI-assisted implementation, OpenAI tools, 2026-12-09.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
import run_precision_v07 as primary_runner
import run_timing_v07 as timing_runner
from volmemory.inference_v07 import (PRIMARY_D, PRIMARY_NAMES, PRIMARY_MATRIX,
    TIMING_D, TIMING_NAMES, TIMING_MATRIX, contrast_blocks, joint_intervals,
    descriptive_t_intervals, prefix_precision)
from volmemory.provenance import historical_source_provenance
from volmemory.verification_v07 import audit_aggregate_ledger, LEDGER_KEYS

LEDGER_METRICS = primary_runner.LEDGER_METRICS
IDENTITY_METRICS = ('variance_identity_error', 'price_return_identity_error',
    'stage_return_identity_error', 'hedge_inventory_identity_error', 'telescoping_error')


def study_spec(study):
    if study == 'precision':
        return primary_runner, PRIMARY_D, PRIMARY_NAMES, PRIMARY_MATRIX
    if study == 'timing':
        return timing_runner, TIMING_D, TIMING_NAMES, TIMING_MATRIX
    raise ValueError('Unknown study')


def committed_bytes(commit, name):
    return subprocess.check_output(['git', 'show', commit + ':' + name], cwd=ROOT)


def verify_manifest(manifest, design, rows, folder, study='precision'):
    """Bind fixed design and source bytes to the committed pre-run protocol."""
    runner, _, names, _ = study_spec(study)
    spec = manifest['specification']
    expected = runner.make_tasks(design)
    for key, value in {'design': design, 'design_sha256': runner.canonical_hash(design),
                       'task_design_sha256': runner.canonical_hash(expected),
                       'planned_runs': len(expected)}.items():
        if spec.get(key) != value:
            raise ValueError('Manifest design/budget mismatch: ' + key)
    if len(rows) != len(expected):
        raise ValueError('Incomplete design; no partial or complete-case inference')
    if study == 'precision':
        primary_runner.validate_production_design(design)
        launch_commit = spec.get('implementation_commit', '')
        if spec.get('protocol_commit') != primary_runner.PROTOCOL_COMMIT:
            raise ValueError('Missing or changed protocol commit')
    else:
        for key, value in {'version':'v0.7-timing', 'repetitions':400,
                           'seed_base':7200000000, 'planned_runs':3600,
                           'planned_runs_per_block':9}.items():
            if design.get(key) != value:
                raise ValueError('Timing production coordinate changed: ' + key)
        old = json.loads((ROOT / 'configs/mechanism_v05.json').read_text())
        if design['base_config'] != old['base_config']:
            raise ValueError('Timing baseline differs from preserved v0.5')
        bs = design['bootstrap']
        for key, value in {'family':list(names), 'repetitions':50000, 'seed':7200990001,
                           'confidence':.95, 'bit_generator':'PCG64',
                           'quantile_method':'higher'}.items():
            if bs.get(key) != value:
                raise ValueError('Timing bootstrap definition changed: ' + key)
        sidecar = json.loads((Path(folder) / 'launch_provenance.json').read_text())
        if (sidecar.get('manifest_sha256') != runner.file_hash(Path(folder) / 'manifest.json')
                or sidecar.get('protocol_commit') != primary_runner.PROTOCOL_COMMIT
                or sidecar.get('runtime_source_matches_launch_commit') is not True):
            raise ValueError('Timing launch sidecar is missing or inconsistent')
        launch_commit = sidecar['implementation_and_launch_commit']
        for filename, recorded in sidecar['runtime_source_sha256'].items():
            if hashlib.sha256(committed_bytes(launch_commit, filename)).hexdigest() != recorded:
                raise ValueError('Timing launch source/commit mismatch: ' + filename)
    protocol = 'research/precision-protocol-v07.md'
    protocol_hash = hashlib.sha256(committed_bytes(primary_runner.PROTOCOL_COMMIT, protocol)).hexdigest()
    if spec.get('protocol_sha256') != protocol_hash or runner.file_hash(ROOT / protocol) != protocol_hash:
        raise ValueError('Frozen protocol SHA mismatch')
    filename = f'configs/{study}_v07.json'
    if json.loads(committed_bytes(launch_commit, filename)) != design:
        raise ValueError('Design differs from committed implementation')
    if json.loads((ROOT / filename).read_text()) != design:
        raise ValueError('Current production configuration changed')
    required = {'src/volmemory/market.py', 'src/volmemory/config.py',
                'src/volmemory/black_scholes.py', 'src/volmemory/metrics.py',
                'src/volmemory/experimental_v05.py', 'src/volmemory/verification_v07.py'}
    required.add('src/volmemory/provenance.py' if study == 'precision'
                 else 'src/volmemory/experimental_v07.py')
    if set(spec['engine_files_sha256']) != required:
        raise ValueError('Missing/unplanned runtime source hashes')
    sources = dict(spec['engine_files_sha256'])
    sources[f'scripts/run_{study}_v07.py'] = spec['runner_sha256']
    sources['scripts/run_mechanism_v05.py'] = spec[
        'adapter_dependency_sha256' if study == 'precision' else 'metric_auditor_sha256']
    sources['research/dtype-fix-v07.json'] = spec['dtype_fix_record_sha256']
    for filename, recorded in sources.items():
        if (runner.file_hash(ROOT / filename) != recorded
                or hashlib.sha256(committed_bytes(launch_commit, filename)).hexdigest() != recorded):
            raise ValueError('Current/committed runtime source hash mismatch: ' + filename)
    for filename in ('src/volmemory/market.py', 'src/volmemory/experimental_v05.py'):
        historical_source_provenance(ROOT, filename)
    namespace = primary_runner.verify_namespace_separation(
        json.loads((ROOT / 'configs/precision_v07.json').read_text()))
    return {'verified': True, 'implementation_commit': launch_commit,
            'protocol_commit': primary_runner.PROTOCOL_COMMIT,
            'protocol_sha256': protocol_hash, 'runtime_files_checked': len(sources),
            'rng_namespace_audit': namespace}


def build_blocks(rows, design, study='precision'):
    """Strict complete-block coordinates, states, metrics and common-random tape."""
    runner, d_names, _, _ = study_spec(study)
    expected = {task['run_id']: task for task in runner.make_tasks(design)}
    if len(rows) != len(expected):
        raise ValueError('Incomplete design; every planned row is required')
    actual, tape_by_rep = {}, {}
    strings = ['scenario', 'sigma_mode', 'rho_mode', 'config_sha256', 'task_sha256']
    if study == 'timing': strings.append('hedge_quote')
    numbers = ('replication', 'seed', 'window', 'a', 'b', 'hedge_impact_scale')
    metrics = [*runner.METRICS, *runner.DIAGNOSTIC_METRICS, *LEDGER_METRICS,
               'engine_metric_max_abs_error', 'elapsed_seconds', 'sigma_floor_hits']
    if study == 'timing': metrics.append('mean_instantaneous_background_gamma_gain')
    identity = list(IDENTITY_METRICS)
    if study == 'precision':
        identity += ['zero_impact_price_error', 'fixed_sigma_price_error', 'fixed_sigma_holdings_error']
    for row in rows:
        key = row.get('run_id')
        if key in actual or key not in expected:
            raise ValueError('Duplicate or unplanned run identifier')
        task = expected[key]
        if any(str(row.get(field)) != str(task[field]) for field in strings):
            raise ValueError('Run metadata differs from planned task: ' + key)
        if any(not np.isfinite(float(row[field])) or float(row[field]) != task[field] for field in numbers):
            raise ValueError('Run coordinates differ from planned task: ' + key)
        for status, error in (('status', 'error'), ('block_control_status', 'block_control_error')):
            if row.get(status) != 'ok' or str(row.get(error, '')).strip():
                raise ValueError('Failed/missing run or block control; no row removal permitted')
        if any(not np.isfinite(float(row[name])) for name in metrics):
            raise ValueError('Nonfinite recorded metric: ' + key)
        limits = {name: 2e-12 for name in identity}
        limits.update(aggregate_cash_relative_error=1e-10, aggregate_stock_relative_error=1e-10,
                      expected_cash_formula_relative_error=2e-12)
        if any(not 0 <= float(row[name]) <= bound for name, bound in limits.items()):
            raise ValueError('Recorded conservation/identity check failed: ' + key)
        if row.get('trajectory_file') != f'paths/{key}.npz':
            raise ValueError('Saved trajectory path does not match run identifier')
        for name in ('trajectory_sha256', 'random_tape_sha256'):
            value = str(row.get(name, ''))
            if len(value) != 64 or set(value) - set('0123456789abcdef'):
                raise ValueError('Missing/invalid path or innovation-tape hash')
        tape_by_rep.setdefault(int(row['replication']), set()).add(row['random_tape_sha256'])
        actual[key] = row
    if any(len(values) != 1 for values in tape_by_rep.values()):
        raise ValueError('Different innovation tapes within seed block')
    if len({next(iter(v)) for v in tape_by_rep.values()}) != design['repetitions']:
        raise ValueError('Repeated innovation tape across nominally independent blocks')
    d = np.empty((design['repetitions'], len(d_names)))
    for rep in range(design['repetitions']):
        for k, name in enumerate(d_names):
            if study == 'precision':
                scenario = f'factorial-a{name[1]}b{name[2]}'
                ids = [primary_runner.run_id(rep, scenario, w) for w in design['windows']]
            else:
                quote, rho = name[2:].rsplit('_', 1)
                scenario = f'timing-{quote}-rho-{rho}'
                ids = [f't07-r{rep:04d}-{scenario}-w{w:03d}' for w in design['windows']]
            d[rep, k] = float(actual[ids[0]]['realized_volatility']) - float(actual[ids[1]]['realized_volatility'])
    c, identities = contrast_blocks(d, study)
    return d, c, identities


def audit_saved_paths(rows, design, folder, study='precision'):
    """Recompute stored metrics, ledger and stage identities on every full path."""
    runner, _, _, _ = study_spec(study)
    maximum, ledger_maximum, timing_maximum = 0., 0., 0.
    controls = {}
    for row in rows:
        file = Path(folder) / row['trajectory_file']
        if not file.is_file() or runner.file_hash(file) != row['trajectory_sha256']:
            raise ValueError('Missing/changed trajectory: ' + row['run_id'])
        with np.load(file, allow_pickle=False) as data:
            required = set(runner.PATH_KEYS) | set(LEDGER_KEYS)
            if set(data.files) != required:
                raise ValueError('Unexpected/missing saved trajectory arrays: ' + row['run_id'])
            cfg = {**design['base_config'], 'window':int(row['window'])}
            metrics = runner.path_metrics(data, cfg, float(row['hedge_impact_scale']))
            metrics.update(audit_aggregate_ledger(data, cfg))
            if study == 'timing':
                quote = np.asarray(data['hedge_observed_prices'])
                gamma = np.asarray(data['instantaneous_background_gamma_gain'])
                if (quote.shape != (cfg['steps'],) or gamma.shape != (cfg['steps'],)
                        or not np.isfinite(quote).all() or not np.isfinite(gamma).all()
                        or (quote <= 0).any()):
                    raise ValueError('Invalid timing diagnostic path')
                expected_quote = data['prices'][:-1]
                expected_gamma = np.zeros(cfg['steps'])
                if row['hedge_quote'] == 'post_background':
                    expected_quote = expected_quote * np.exp(data['base_returns'])
                    expected_gamma = data['gamma_gain']
                errors = [float(np.max(np.abs(np.log(quote / expected_quote)))),
                          float(np.max(np.abs(gamma - expected_gamma)))]
                timing_maximum = max(timing_maximum, *errors)
                if max(errors) > 2e-12:
                    raise ArithmeticError('Timing quote/gamma identity failed')
                metrics['mean_instantaneous_background_gamma_gain'] = float(gamma[cfg['burn_in']:].mean())
            elif row['scenario'] in ('donor', 'zero_impact', 'fixed_sigma'):
                controls[(int(row['replication']), row['scenario'], int(row['window']))] = {
                    'prices': data['prices'].copy(), 'holdings': data['dealer_holdings'].copy()}
            for name, value in metrics.items():
                difference = abs(value - float(row[name]))
                maximum = max(maximum, difference)
                if name in LEDGER_METRICS: ledger_maximum = max(ledger_maximum, difference)
                if not np.isclose(value, float(row[name]), rtol=2e-10, atol=2e-12):
                    raise ArithmeticError('Saved metric mismatch: ' + row['run_id'] + '/' + name)
    control_maximum = 0.
    if study == 'precision':
        for rep in range(design['repetitions']):
            donor, zero = controls[(rep, 'donor', 10)], controls[(rep, 'zero_impact', 120)]
            short, long = controls[(rep, 'fixed_sigma', 10)], controls[(rep, 'fixed_sigma', 120)]
            errors = [np.max(np.abs(np.log(donor['prices'] / zero['prices']))),
                      np.max(np.abs(np.log(short['prices'] / long['prices']))),
                      np.max(np.abs(short['holdings'] - long['holdings']))]
            control_maximum = max(control_maximum, *errors)
            if max(errors) > 2e-12:
                raise ArithmeticError('Saved cross-window control failed')
    return {'performed':True, 'paths_checked':len(rows),
            'maximum_metric_absolute_difference':float(maximum),
            'maximum_ledger_metric_absolute_difference':float(ledger_maximum),
            'maximum_cross_window_control_error':float(control_maximum),
            'maximum_timing_diagnostic_error':float(timing_maximum),
            'scope':'Compact aggregate conservation and path identities; not per-agent transaction reconstruction.'}


def write_csv(path, rows, fields=None):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def old_replication_comparison(result):
    """Keep old three-family intervals intact; never pool new and old samples."""
    folder = ROOT / 'results/mechanism-v05'
    old = json.loads((folder / 'analysis.json').read_text())
    if old['runs_csv_sha256'] != primary_runner.file_hash(folder / 'runs.csv') or old['n_seed_blocks'] != 200:
        raise ValueError('Archived comparison analysis has stale CSV provenance')
    output = []
    for new, previous in (('S1','C_sigma'), ('R1','C_rho'), ('I','C_interaction')):
        for label, estimate, n, family in (
                ('v0.5 archived',old['primary_C'][previous],200,3),
                ('v0.7 new',result['estimates'][new],800,5)):
            output.append({'study':label, 'contrast':new, 'n_seed_blocks':n,
                'simultaneous_family_size':family,
                'estimate_percentage_points':estimate['estimate_percentage_points'],
                'lower_percentage_points':estimate['interval_percentage_points'][0],
                'upper_percentage_points':estimate['interval_percentage_points'][1],
                'standard_error_percentage_points':100 * estimate['standard_error']})
    return {'rows':output, 'old_analysis_sha256':primary_runner.file_hash(folder / 'analysis.json'),
            'old_runs_sha256':primary_runner.file_hash(folder / 'runs.csv'),
            'scope':'Independent ensembles shown separately; old joint family3 differs from new family5. No pooling.'}


def make_figures(result, blocks, target, study='precision'):
    cache = Path(tempfile.gettempdir()) / 'volmemory-matplotlib-cache'
    cache.mkdir(exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(cache))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
        'axes.titlesize':13, 'axes.titleweight':'bold', 'pdf.fonttype':42,
        'axes.spines.top':False, 'axes.spines.right':False})
    names = result['family']
    n = result['n_seed_blocks']
    colors = ['#197990','#197990','#B76632','#B76632','#6C577D'] if study == 'precision' else ['#197990','#B76632','#6C577D']
    labels = ([r'$S_0$ · своя $\sigma$ при внешней $\rho$',r'$S_1$ · своя $\sigma$ при собственной $\rho$',
               r'$R_0$ · своя $\rho$ при внешней $\sigma$',r'$R_1$ · своя $\rho$ при собственной $\sigma$',
               r'$I = S_1 - S_0 = R_1 - R_0$'] if study == 'precision' else
              [r'$T_{\mathrm{own}}$ · изменение при собственной $\rho$',
               r'$T_{\mathrm{donor}}$ · изменение при внешней $\rho$',
               r'$T_{\mathrm{interaction}} = T_{\mathrm{own}} - T_{\mathrm{donor}}$'])
    symbolic_names = ([r'$S_0$',r'$S_1$',r'$R_0$',r'$R_1$',r'$I$'] if study=='precision' else
                      [r'$T_{\mathrm{own}}$',r'$T_{\mathrm{donor}}$',r'$T_{\mathrm{interaction}}$'])
    unit = 'Процентные пункты годовой волатильности'
    foot = (f'{n} независимых сценариев (seed-блоков) · 50 000 перевыборок · одновременные 95% интервалы ({len(names)}).\n'
            'Фиксированная калибровка. Интервалы не включают неопределённость спецификации модели.')
    def save(fig, suffix, caption):
        fig.savefig(target / f'{study}_{suffix}.pdf', bbox_inches='tight')
        fig.savefig(target / f'{study}_{suffix}.png', dpi=220, bbox_inches='tight')
        plt.close(fig)
        (target / f'{study}_{suffix}_caption.txt').write_text(caption + '\n')
    def style(ax):
        ax.axvline(0,color='#919699',lw=.8,ls='--',zorder=0)
        ax.grid(axis='x',color='#dfe3e5',lw=.6)
        ax.spines['left'].set_visible(False)
        ax.set_xlabel(unit)
    fig,ax = plt.subplots(figsize=(10.5,5.3),layout='constrained')
    for k,name in enumerate(names):
        item = result['estimates'][name]
        lo,hi = item['interval_percentage_points']
        ax.plot([lo,hi],[k,k],color=colors[k],lw=3)
        ax.scatter(item['estimate_percentage_points'],k,color=colors[k],s=42,zorder=3)
    ax.set_yticks(range(len(names)), labels)
    ax.invert_yaxis(); style(ax)
    ax.set_title('Условные эффекты собственной истории' if study == 'precision' else
                 'Как цена начала дня меняет эффект короткого окна',loc='left',pad=14)
    fig.supxlabel(foot,fontsize=9)
    save(fig,'contrasts',foot + '\nD=V(10)−V(120). ' + ('I — взаимодействие, не третий аддитивный канал.' if study=='precision' else
        'Каждый T сравнивает start с post_background; sigma всегда own. Это отдельная вторичная семья, без общей гарантии с основной.'))
    if study == 'precision':
        # A presentation view of two already computed family-five intervals.
        # No new bootstrap, subfamily critical value, or outcome selection.
        fig,ax=plt.subplots(figsize=(10.2,3.8),layout='constrained')
        for k,name in enumerate(('S1','R1')):
            item=result['estimates'][name]
            lo,hi=item['interval_percentage_points'];mean=item['estimate_percentage_points']
            color=['#197990','#B76632'][k]
            ax.plot([lo,hi],[k,k],lw=3.5,color=color)
            ax.scatter(mean,k,s=55,color=color,zorder=3)
            ax.annotate(f'{mean:+.3f}  [{lo:+.3f}; {hi:+.3f}]',(mean,k),
                        xytext=(0,14),textcoords='offset points',ha='center',fontsize=10,color=color)
        ax.set_yticks([0,1],[r'$S_1$ · оценка волатильности дилером',
                             r'$R_1$ · согласованность шумовых заявок'])
        ax.set_ylim(1.45,-.5);style(ax)
        ax.set_xlabel('Изменение эффекта короткого окна, п.п. годовой волатильности')
        ax.set_title('Два эффекта собственной истории',loc='left',pad=14)
        fig.supxlabel('Переход от внешней к собственной истории; другой источник истории остаётся собственным.\n'
                      f'{n} независимых сценариев. Показаны 2 из 5 одновременных 95% интервалов; общая поправка сохранена.',fontsize=9)
        save(fig,'s1_r1_focus',
             'Презентационный вид заранее выбранных S1 и R1. Точки и интервалы точно перенесены из основной семьи пяти; '
             'никакой новой интервальной семьи, bootstrap или отбора по результату не создаётся. '
             'S1=D11−D01, R1=D11−D10. В каждом случае второй источник истории остаётся own. '
             'Единицы — п.п. годовой волатильности; показано изменение разности V10−V120, а не уровень волатильности. '
             f'{n} независимых seed-блоков, B=50000; неопределённость калибровки и спецификации не включена.')
        fig,ax = plt.subplots(figsize=(8,2.7),layout='constrained')
        item=result['estimates']['S0'];lo,hi=item['interval_percentage_points']
        ax.plot([lo,hi],[0,0],lw=3,color=colors[0]);ax.scatter(item['estimate_percentage_points'],0,color=colors[0],s=40)
        ax.set_yticks([0],[r'$S_0$']); ax.set_ylim(-.5,.5);style(ax)
        ax.ticklabel_format(axis='x',style='plain',useOffset=False)
        ax.set_title(r'$S_0$ крупнее: отдельная шкала',loc='left')
        fig.supxlabel('Тот же интервал общей семьи из пяти. Масштаб отличается от основного рисунка.',fontsize=9)
        save(fig,'sigma_donor_zoom',foot + '\nУвеличенная шкала S0; интервал не пересчитан и не является отдельным тестом.')
    fig,axes = plt.subplots(len(names),1,figsize=(10,1.35*len(names)+1.4),sharex=True,layout='constrained')
    jitter = .22 * np.sin(np.arange(n) * 2.399963229728653)
    for k,(ax,name) in enumerate(zip(axes,names)):
        values = 100 * blocks[:,k]
        ax.scatter(values,jitter,s=7,alpha=.43,color=colors[k],linewidths=0,rasterized=False)
        ax.axvline(float(values.mean()),color=colors[k],lw=1.6)
        ax.axvline(0,color='#999999',lw=.6,ls='--')
        ax.set_yticks([]);ax.set_ylabel(symbolic_names[k],rotation=0,labelpad=15)
        ax.set_ylim(-.35,.35);ax.spines['left'].set_visible(False)
        ax.grid(axis='x',color='#e4e6e8',lw=.5)
    axes[-1].set_xlabel(unit)
    fig.suptitle('Все seed-контрасты: разброс сценариев, не ошибка среднего',x=.05,ha='left',fontsize=13)
    fig.supxlabel(f'По {n} точек в строке. Общая шкала включает все наблюдения; линия — среднее.\n'
                  'Вертикальное смещение служит только читаемости. Строки зависимы внутри seed-блока.',fontsize=9)
    save(fig,'seed_distribution',f'Все {n}×{len(names)} seed-контрасты, без удаления крайних значений. '
         'Единицы — п.п. годовой волатильности. Вертикальный jitter детерминирован и не кодирует показатель. '
         'Распределение сценариев нельзя читать как CI среднего; один seed создаёт несколько зависимых строк.')
    prefixes=result['fixed_prefix_precision']
    fig,ax = plt.subplots(figsize=(8.5,4.7),layout='constrained')
    for k,name in enumerate(names):
        selected=[x for x in prefixes if x['contrast']==name]
        ax.plot([x['n_seed_blocks'] for x in selected],
                [x['standard_error_percentage_points'] for x in selected],
                marker='o',ms=4,color=colors[k],ls='--' if k%2 else '-',label=symbolic_names[k])
    ax.set_xticks(sorted({x['n_seed_blocks'] for x in prefixes}))
    ax.set_ylim(bottom=0);ax.set_xlabel('Число независимых seed-блоков в фиксированном префиксе')
    ax.set_ylabel('MCSE среднего, п.п. годовой волатильности')
    ax.set_title('Точность среднего на заранее заданных префиксах',loc='left')
    ax.grid(color='#e2e5e7',lw=.6);ax.legend(frameon=False,ncol=len(names))
    fig.supxlabel('Описательная проверка после полного запуска; не правило остановки и не sequential test.',fontsize=9)
    save(fig,'mcse',f'N={n}. MCSE=sd(seed-контрастов,ddof=1)/sqrt(N). '
         'Префиксы 100/200/400/800 (800 только в основном опыте) зависимы, бюджет фиксирован заранее. '
         'Это точность ансамблевого среднего при фиксированной модели, не неопределённость исторической калибровки.')
    fig,ax = plt.subplots(figsize=(10,4.8),layout='constrained')
    for k,(name,item) in enumerate(result['descriptive_D'].items()):
        ax.plot(item['interval_percentage_points'],[k,k],lw=2.5,color='#5D7180')
        ax.scatter(item['estimate_percentage_points'],k,color='#5D7180',s=30)
    d_labels=([r'$D_{00}$ · внешние $\sigma$ и $\rho$',r'$D_{01}$ · внешняя $\sigma$, своя $\rho$',
               r'$D_{10}$ · своя $\sigma$, внешняя $\rho$',r'$D_{11}$ · свои $\sigma$ и $\rho$']
              if study=='precision' else
              [r'$D_{\mathrm{post},0}$ · цена после фона; внешняя $\rho$',
               r'$D_{\mathrm{post},1}$ · цена после фона; своя $\rho$',
               r'$D_{\mathrm{start},0}$ · цена начала дня; внешняя $\rho$',
               r'$D_{\mathrm{start},1}$ · цена начала дня; своя $\rho$'])
    ax.set_yticks(range(4),d_labels);ax.invert_yaxis();style(ax)
    ax.set_title('Эффект окна 10 дней минус 120 дней',loc='left')
    fig.supxlabel(f'{n} seed-блоков · отдельные описательные 95% t-интервалы.\n'
                  'Нет совместного покрытия четырёх D или покрытия вместе с основной интервальной семьёй.',fontsize=9)
    save(fig,'window_effects',f'Четыре D, {n} независимых блоков. Индивидуальные t-интервалы с {n-1} степенями свободы. '
         'Единицы — п.п. годовой волатильности; D не является чистым gamma-каналом.')
    if study=='precision':
        comparison=result['archived_replication_comparison']['rows']
        fig,ax=plt.subplots(figsize=(9,4.2),layout='constrained')
        for k,name in enumerate(('S1','R1','I')):
            for j,label in enumerate(('v0.5 archived','v0.7 new')):
                item=next(x for x in comparison if x['contrast']==name and x['study']==label)
                y=k+(-.12 if j==0 else .12);color=['#87949B','#197990'][j]
                ax.plot([item['lower_percentage_points'],item['upper_percentage_points']],[y,y],color=color,lw=2.5,
                        label=['v0.5: 200 блоков, семья 3','v0.7: 800 новых блоков, семья 5'][j] if k==0 else None)
                ax.scatter(item['estimate_percentage_points'],y,color=color,s=32)
        ax.set_yticks(range(3),[r'$S_1$ / прежний $C_\sigma$',r'$R_1$ / прежний $C_\rho$',r'$I$ / прежнее взаимодействие'])
        ax.invert_yaxis();style(ax);ax.legend(frameon=False,loc='lower right',fontsize=9)
        ax.set_title('Независимый повтор: старые и новые блоки отдельно',loc='left')
        fig.supxlabel('95% max-|t| интервалы имеют разный состав семьи. Данные не объединены.',fontsize=9)
        save(fig,'replication_comparison','Старые 200 и новые 800 блоков не объединены. '
             'Старые интервалы сохранены для семьи из трёх; новые из семьи пяти. '
             'Поэтому изменение ширины нельзя приписывать только N. Нет общего покрытия двух ансамблей.')


def analyze(folder, output=None, study='precision'):
    folder=Path(folder)
    manifest=json.loads((folder/'manifest.json').read_text())
    design=manifest['specification']['design']
    runner,d_names,names,matrix=study_spec(study)
    with (folder/'runs.csv').open(newline='') as handle: rows=list(csv.DictReader(handle))
    provenance=verify_manifest(manifest,design,rows,folder,study)
    d,c,identities=build_blocks(rows,design,study)
    print(f'{study}: complete {len(d)} blocks; auditing {len(rows)} saved paths',flush=True)
    paths=audit_saved_paths(rows,design,folder,study)
    bs=design['bootstrap']
    result=joint_intervals(c,names,bs['repetitions'],bs['seed'],bs['confidence'])
    result.update(study=study,stage='fixed_followup_after_v0.5.1',
        independent_unit='seed block, not time step or intervention branch',
        units='annualized volatility fraction; percentage-point fields multiply by 100',
        contrast_matrix=matrix.tolist(),d_order=list(d_names),
        planned_runs=len(rows),failed_runs=0,provenance=provenance,
        block_identity_audit=identities,path_audit=paths,
        manifest_sha256=runner.file_hash(folder/'manifest.json'),
        design_sha256=runner.canonical_hash(design),runs_csv_sha256=runner.file_hash(folder/'runs.csv'),
        analysis_script_sha256={f'scripts/analyze_{s}_v07.py':runner.file_hash(ROOT/f'scripts/analyze_{s}_v07.py')
                               for s in (['precision'] if study=='precision' else ['precision','timing'])},
        inference_helper_sha256=runner.file_hash(ROOT/'src/volmemory/inference_v07.py'),
        descriptive_D=descriptive_t_intervals(d,d_names,bs['confidence']),
        fixed_prefix_precision=prefix_precision(c,names),
        no_equivalence_claim=True,no_additional_seeds_for_interval_width=True)
    if study=='precision':
        result['planning_target_halfwidth_percentage_points']=.05
        result['planning_target_is_guarantee_or_equivalence_margin']=False
        result['archived_replication_comparison']=old_replication_comparison(result)
    result['descriptive_scenario_means']={}
    for scenario,window in sorted({(r['scenario'],int(r['window'])) for r in rows}):
        selected=[r for r in rows if r['scenario']==scenario and int(r['window'])==window]
        result['descriptive_scenario_means'][f'{scenario}-w{window}']={
            metric:float(np.mean([float(r[metric]) for r in selected]))
            for metric in runner.METRICS+runner.DIAGNOSTIC_METRICS}
    target=Path(output) if output else folder
    target.mkdir(parents=True,exist_ok=True)
    runner.atomic_json(target/'analysis.json',result)
    effects=[{'replication':rep,'seed':design['seed_base']+rep,
              **dict(zip(d_names,d[rep])),**dict(zip(names,c[rep]))} for rep in range(len(d))]
    write_csv(target/'block_effects.csv',effects)
    summaries=[]
    for section in ('estimates','descriptive_D'):
        for name,item in result[section].items():
            summaries.append({'contrast':name,'scope':item['interval_scope'],'n_seed_blocks':len(d),
                'estimate_percentage_points':item['estimate_percentage_points'],
                'standard_error_percentage_points':item['standard_error_percentage_points'],
                'lower_percentage_points':item['interval_percentage_points'][0],
                'upper_percentage_points':item['interval_percentage_points'][1],'status':item['status']})
    write_csv(target/'summary.csv',summaries)
    write_csv(target/'prefix_precision.csv',result['fixed_prefix_precision'])
    if study=='precision':write_csv(target/'replication_comparison.csv',result['archived_replication_comparison']['rows'])
    make_figures(result,c,target,study)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'results/precision-v07')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    result=analyze(args.runs,args.out)
    for name,item in result['estimates'].items():
        print(name,item['estimate_percentage_points'],item['interval_percentage_points'])


if __name__=='__main__':main()
