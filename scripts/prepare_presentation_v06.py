#!/usr/bin/env python3
"""Export existing research evidence for editable presentation charts.

No market simulations, bootstrap runs, hypothesis tests or model changes.
Scientific estimates are copied from frozen analyses, with explicit unit
conversion only. The separate historical illustration applies two strictly
lagged rolling estimators to the same saved FRED SP500 history.

Original AI-assisted implementation, OpenAI tools. Output is deterministic:
python scripts/prepare_presentation_v06.py --out presentation/evidence.json
"""
from __future__ import annotations

import argparse
import csv
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EXTENSION = 'results/extension-v04/analysis.json'
MECHANISM = 'results/mechanism-v05/analysis.json'
CALIBRATION = 'results/calibration-ensemble-v05/analysis.json'
AUDIT = 'results/verification/research-v05-audit.json'
RAW = 'data/raw/sp500.csv'
RAW_METADATA = 'data/raw/sp500.metadata.json'
FRED_SHA256 = 'c953a834947844fadd96daaa6860e862fb16dc8b4952bf77c2456569e7c1bcd2'
MOMENTS = ['realized_volatility', 'excess_kurtosis', 'abs_acf_1_5']


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scaled_interval(interval, scale=100.0):
    if interval is None or len(interval) != 2 or not all(math.isfinite(float(x)) for x in interval):
        raise ValueError('A finite reported interval is required')
    if interval[0] > interval[1]:
        raise ValueError('Reported interval endpoints are reversed')
    return [float(scale * x) for x in interval]


def provenance(source_id, pointer):
    return {'source_id': source_id, 'json_pointer': pointer}


def probability(row, adjusted=False):
    suffix = '_holm' if adjusted else ''
    name = 'p_value' + suffix
    underflow = bool(row.get(name + '_underflow', False))
    return {'value': None if underflow else row[name],
            'log_value': row['log_p_value' + suffix],
            'display': row[name + '_display'], 'numeric_underflow': underflow,
            'note': 'Use display or log_value; null with numeric_underflow=true is not p=0.'}


def primary_tests(analysis):
    labels = {
        'H1': ('Короткое окно повышает реализованную волатильность',
               'E[V(10) − V(120)] при e=1', 'п.п. годовой волатильности'),
        'H2': ('Короткое окно увеличивает оборот хеджирования',
               'E[U(10) − U(120)] при e=1', 'п.п. начального опционного номинала в день'),
        'H3': ('Эффект окна усиливается с экспозицией дилеров',
               'Наклон β в D=α+β(e−1)+ε', 'п.п. годовой волатильности на единицу e')}
    output = []
    for name in ['H1', 'H2', 'H3']:
        row = analysis['replication']['tests'][name]
        if row['status'] != 'estimated' or row['studentized_bootstrap']['status'] != 'estimated':
            raise ValueError('Primary estimate is unavailable: ' + name)
        title, estimand, units = labels[name]
        record = {
            'id': name, 'label_ru': title, 'estimand_ru': estimand,
            'estimate': row['effect_size'] * 100,
            'standard_error': row['standard_error'] * 100,
            'ci95_t_hc3': scaled_interval(row['confidence_interval']),
            'ci95_bootstrap_t': scaled_interval(row['studentized_bootstrap']['confidence_interval']),
            'units': units, 'display_scale_from_raw': 100,
            'estimate_raw': row['effect_size'], 'standard_error_raw': row['standard_error'],
            'ci95_t_hc3_raw': row['confidence_interval'],
            'ci95_bootstrap_t_raw': row['studentized_bootstrap']['confidence_interval'],
            'units_raw': row['effect_units'], 'method': row['method'],
            'alternative': row['alternative'], 'statistic': row['statistic'],
            'degrees_of_freedom': row['degrees_of_freedom'],
            'n_independent_pairs': row.get('n_pairs', row.get('n_independent_pairs')),
            'p_value': probability(row), 'p_value_holm': probability(row, adjusted=True),
            'holm_family_size': 3, 'reject_h0_holm': row['reject_h0_holm'],
            'confidence_level': .95,
            'interval_scope': 'Individual two-sided intervals; the three one-sided p-values use Holm adjustment.',
            'source': provenance('extension_v04', '/replication/tests/' + name)}
        if name in ['H1', 'H2']:
            practical = analysis['replication']['practical_effects'][name]
            record.update(short_mean_raw=practical['short_mean'], long_mean_raw=practical['long_mean'],
                          short_mean=100 * practical['short_mean'], long_mean=100 * practical['long_mean'],
                          relative_change_percent=practical['relative_change_percent'],
                          relative_change_ci95=None,
                          relative_change_note='Ratio of reported means; no relative-change confidence interval was estimated.')
        if name == 'H2':
            record['definition_ru'] = 'Средний дневной денежный оборот дельта-хеджа без сделок открытия/перевыпуска, делённый на начальный совокупный опционный номинал. Относительные +8.46% — отдельная величина, не абсолютные процентные пункты.'
        output.append(record)
    return {'phase': 'v0.4 follow-up on new seeds; same H1-H3 definitions as v0.3',
            'original_v03_sample_pooled': False, 'rows': output,
            'interpretation_ru': 'Условные эффекты при фиксированной модели и калибровке. Student-t/HC3 и bootstrap-интервалы приблизительны; они не учитывают неопределённость модели и калибровки.'}


def window_levels(analysis):
    rows = []
    for item in analysis['replication']['window_summary']:
        row = {'window': item['window'], 'n_runs': item['n_runs']}
        for name, units in [('realized_volatility', '% годовых'),
                            ('hedge_turnover', '% начального опционного номинала в день')]:
            value = item[name]
            row[name] = {'mean': value['mean'] * 100, 'mcse': value['mc_standard_error'] * 100,
                         'ci95': scaled_interval(value['individual_t_confidence_interval']),
                         'units': units, 'mean_raw': value['mean'], 'display_scale_from_raw': 100}
        rows.append(row)
    endpoints = [row for row in rows if row['window'] in [10, 120]]
    return {'exposure': 1.0, 'paired_windows': [10, 120], 'n_pairs': 500,
            'short_long_rows': endpoints, 'all_five_windows': rows,
            'interval_scope': 'Individual descriptive Student-t intervals for means, not paired-effect intervals.',
            'note_ru': 'H1 проверяет парную разность на одинаковых seed. Пересечение интервалов отдельных средних не определяет значимость парной разности.',
            'source': provenance('extension_v04', '/replication/window_summary')}


def paired_window_points(root, analysis):
    """Export all 500 observed seed pairs for an editable paired/scatter chart."""
    with (root / 'results/extension-v04/runs.csv').open(newline='') as handle:
        selected = [row for row in csv.DictReader(handle) if row['block'] == 'replication'
                    and row['scenario'] == 'baseline' and float(row['exposure']) == 1.0
                    and int(row['window']) in (10, 120)]
    index = {(int(row['replication']), int(row['window'])): row for row in selected}
    if len(selected) != 1000 or len(index) != 1000:
        raise ValueError('Expected exactly 500 distinct H1 short/long pairs')
    points = []
    for rep in range(500):
        short, long = index[rep, 10], index[rep, 120]
        if short['status'] != 'ok' or long['status'] != 'ok' or short['error'] or long['error']:
            raise ValueError('Failed run in the paired H1 chart data')
        if int(short['seed']) != int(long['seed']) or int(short['seed']) != 900020000 + rep:
            raise ValueError('H1 pair does not match the fixed seed design')
        v10, v120 = float(short['realized_volatility']), float(long['realized_volatility'])
        u10, u120 = float(short['hedge_turnover']), float(long['hedge_turnover'])
        points.append({'replication': rep, 'seed': int(short['seed']),
                       'short_volatility_percent': 100 * v10, 'long_volatility_percent': 100 * v120,
                       'volatility_difference_percentage_points': 100 * (v10 - v120),
                       'short_turnover_percent_notional_per_day': 100 * u10,
                       'long_turnover_percent_notional_per_day': 100 * u120,
                       'turnover_difference_percentage_points_notional_per_day': 100 * (u10 - u120)})
    mean_difference = math.fsum(row['volatility_difference_percentage_points'] for row in points) / 500
    published = analysis['replication']['tests']['H1']['effect_size'] * 100
    if abs(mean_difference - published) > 1e-12:
        raise ArithmeticError('Exported pair mean differs from the frozen H1 estimate')
    return {'n_pairs': 500, 'exposure': 1.0, 'windows': [10, 120], 'rows': points,
            'no_resampling_or_selection': True,
            'source': {'source_id': 'extension_v04_runs',
                       'filter': 'block=replication; scenario=baseline; exposure=1; window in {10,120}; pair by replication and seed'}}


def exposure_effects(analysis):
    simultaneous = analysis['replication']['simultaneous_exposure_intervals']
    individual = {float(row['exposure']): row for row in analysis['replication']['sensitivity']}
    if simultaneous['status'] != 'estimated' or simultaneous['family_size'] != 5:
        raise ValueError('Five simultaneous exposure intervals are required')
    rows = []
    for item in simultaneous['intervals']:
        exposure = float(item['label'])
        rows.append({'exposure': exposure, 'n_pairs': individual[exposure]['n_pairs'],
                     'estimate': 100 * item['estimate'], 'standard_error': 100 * item['standard_error'],
                     'ci95_simultaneous': scaled_interval(item['confidence_interval']),
                     'ci95_individual_bootstrap_t': scaled_interval(individual[exposure]['studentized_bootstrap']['confidence_interval']),
                     'units': 'п.п. годовой волатильности', 'display_scale_from_raw': 100,
                     'estimate_raw': item['estimate'], 'ci95_simultaneous_raw': item['confidence_interval']})
    return {'estimand': 'E[V(10) − V(120)] at each fixed exposure', 'rows': rows,
            'confidence_level': simultaneous['familywise_confidence_level'], 'family_size': 5,
            'method': simultaneous['method'], 'critical_value': simultaneous['critical_value'],
            'bootstrap_repetitions': simultaneous['bootstrap_repetitions'],
            'interval_scope': 'Approximate simultaneous 95% coverage across these five exposure effects only.',
            'source': provenance('extension_v04', '/replication/simultaneous_exposure_intervals')}


def mechanism_effects(analysis):
    definitions = {
        'C_sigma': ('D11 − D01', 'Собственная sigma-петля при собственной rho'),
        'C_rho': ('D11 − D10', 'Собственная rho-петля при собственной sigma'),
        'C_interaction': ('D11 − D10 − D01 + D00', 'Взаимодействие двух переключателей')}
    output = {'n_seed_blocks': analysis['n_seed_blocks'], 'market_runs': analysis['planned_runs'],
              'bootstrap_repetitions': analysis['bootstrap_repetitions'], 'primary_contrasts': [],
              'descriptive_window_effects': [], 'confidence_level': analysis['confidence'],
              'simultaneous_family_size': 3, 'simultaneous_critical_value': analysis['simultaneous_critical_value'],
              'units': 'п.п. годовой волатильности',
              'note_ru': 'Dab — эффект окна10−120; a управляет источником sigma, b — источником rho; 1=own, 0=donor. Контрасты не являются аддитивными долями причинности. D00 не является чистым gamma-эффектом.'}
    for section, target in [('primary_C', 'primary_contrasts'), ('descriptive_D', 'descriptive_window_effects')]:
        for name, value in analysis[section].items():
            record = {'id': name, 'estimate': value['estimate_percentage_points'],
                      'standard_error': value['standard_error'] * 100,
                      'ci95': value['interval_percentage_points'],
                      'units': 'п.п. годовой волатильности', 'estimate_raw': value['estimate'],
                      'ci95_raw': value['interval'], 'display_scale_from_raw': 100,
                      'interval_scope': value['interval_scope'], 'excludes_zero': value['excludes_zero'],
                      'source': provenance('mechanism_v05', '/' + section + '/' + name)}
            if section == 'primary_C':
                record['formula'], record['label_ru'] = definitions[name]
                record['method'] = 'joint seed-block studentized bootstrap max-|t|, family of three'
            else:
                a, b = int(name[1]), int(name[2])
                record.update(a=a, b=b, sigma_source=['donor', 'own'][a], rho_source=['donor', 'own'][b],
                              method='pointwise descriptive studentized bootstrap')
            if record['ci95'] != scaled_interval(value['interval']):
                raise ValueError('Inconsistent saved percentage-point interval: ' + name)
            output[target].append(record)
    return output


def calibration_evidence(analysis):
    baseline = next(row for row in analysis['candidates'] if row['candidate_id'] == 50)
    labels = {'realized_volatility': ('Годовая волатильность', '% годовых', 100),
              'excess_kurtosis': ('Эксцесс доходностей', 'безразмерная величина', 1),
              'abs_acf_1_5': ('Средняя ACF(|r|), лаги1–5', 'коэффициент корреляции', 1)}
    comparisons = []
    for key in MOMENTS:
        label, units, scale = labels[key]
        value = baseline['validation']['moments'][key]
        actual = analysis['empirical']['train'][key]
        if actual != value['target']:
            raise ValueError('Validation target is not the historical train target')
        comparisons.append({'metric': key, 'label_ru': label, 'units': units,
                            'model_mean': value['mean'] * scale, 'model_mcse': value['mcse'] * scale,
                            'model_ci95': scaled_interval(value['mean_ci95'], scale),
                            'actual': actual * scale, 'actual_ci95': None,
                            'model_mean_raw': value['mean'], 'actual_raw': actual,
                            'display_scale_from_raw': scale, 'model_n_runs': value['n'],
                            'gate_passed': value['passed'], 'absolute_error_plus_mc_halfwidth': value['error_plus_mc_halfwidth'] * scale,
                            'fixed_tolerance': value['tolerance'] * scale,
                            'source': provenance('calibration_v05', '/candidates/[candidate_id=50]/validation/moments/' + key)})
    effects = []
    for candidate in analysis['candidates']:
        entry = {'candidate_id': candidate['candidate_id'], 'is_baseline': candidate['candidate_id'] == 50,
                 'parameters': candidate['parameters'], 'n_pairs': candidate['effects']['complete_pairs'],
                 'train_gate_passed': candidate['train']['passed'], 'validation_gate_passed': candidate['validation']['passed'],
                 'train_failure_reasons': candidate['train']['failure_reasons'],
                 'validation_failure_reasons': candidate['validation']['failure_reasons']}
        for key, units in [('volatility_difference', 'п.п. годовой волатильности'),
                           ('turnover_difference', 'п.п. начального опционного номинала в день')]:
            value = candidate['effects'][key]
            entry[key] = {'estimate': 100 * value['mean'], 'mcse': 100 * value['mcse'],
                          'ci95': scaled_interval(value['mean_ci95']), 'units': units,
                          'estimate_raw': value['mean'], 'ci95_raw': value['mean_ci95'],
                          'display_scale_from_raw': 100}
        effects.append(entry)
    return {'baseline_candidate_id': 50, 'baseline_parameters': baseline['parameters'],
            'historical_target_period': '2017–2022', 'historical_target_return_count': analysis['empirical']['train_n'],
            'model_validation_runs': 40, 'model_validation_return_count_per_run': 1509,
            'baseline_model_vs_actual': comparisons, 'candidate_effects': effects,
            'candidate_count': len(effects), 'train_gate_passed_count': len(analysis['train_gate_passed_ids']),
            'validation_gate_passed_count': len(analysis['validation_gate_passed_ids']),
            'train_gate_passed_ids': analysis['train_gate_passed_ids'],
            'validation_gate_passed_ids': analysis['validation_gate_passed_ids'],
            'empty_gate_conclusion': analysis['empty_gate_conclusion'],
            'candidate_effect_intervals': 'Pointwise descriptive Student-t Monte Carlo intervals; not simultaneous, not parameter uncertainty.',
            'validation_scope_ru': 'Новые независимые simulation-seeds, та же историческая train-цель2017–2022. Это не сравнение с новым историческим holdout. Период2023–2025 уже использовался при разработке.',
            'actual_uncertainty_note_ru': 'Для исторической точки здесь не изображается доверительный интервал. Модельный интервал отражает только MC-неопределённость среднего по40траекториям.',
            'gate_scope_ru': 'Заранее фиксированный инженерный фильтр, не требование преподавателя и не совместный95%-й тест. Провал10кандидатов не доказывает невозможность всей модели.',
            'source': provenance('calibration_v05', '/candidates')}


def rolling_sigma_past(returns, position, window):
    """Sigma at trading date t uses r[t-window:t], excluding r[t]."""
    if position < window:
        raise ValueError('Insufficient completed history')
    history = returns[position-window:position]
    mean = math.fsum(history) / window
    return math.sqrt(252.0 * math.fsum((value - mean) ** 2 for value in history) / (window - 1))


def historical_illustration(root, metadata):
    path = root / RAW
    if sha256(path) != FRED_SHA256 or metadata['sha256'] != FRED_SHA256:
        raise ValueError('Historical illustration requires the frozen FRED CSV')
    prices = []
    with path.open(newline='') as handle:
        for row in csv.DictReader(handle):
            day = date.fromisoformat(row['observation_date'])
            raw = row['SP500'].strip()
            if raw in ('', '.'):
                continue
            value = float(raw)
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Invalid historical price')
            if day <= date(2022, 12, 31):
                prices.append((day, value))
    if any(prices[i][0] <= prices[i-1][0] for i in range(1, len(prices))):
        raise ValueError('Historical dates must be unique and increasing')
    dates = [point[0] for point in prices[1:]]
    returns = [math.log(prices[i][1] / prices[i-1][1]) for i in range(1, len(prices))]
    if len(returns) != 1509:
        raise ValueError('Frozen historical train return count differs')
    rows = []
    for position, day in enumerate(dates):
        if day.year != 2022:
            continue
        values = {w: rolling_sigma_past(returns, position, w) for w in (10, 120)}
        rows.append({'date': day.isoformat(), 'information_through_date': dates[position-1].isoformat(),
                     'history_start_10': dates[position-10].isoformat(),
                     'history_start_120': dates[position-120].isoformat(),
                     'sigma_10_percent': values[10] * 100, 'sigma_120_percent': values[120] * 100,
                     'sigma_10_raw': values[10], 'sigma_120_raw': values[120],
                     'current_day_return_percent': returns[position] * 100})
    if len(rows) != 251 or rows[0]['date'] != '2022-01-03' or rows[-1]['date'] != '2022-12-30':
        raise ValueError('Unexpected fixed illustration calendar')
    # Guard the information boundary explicitly using a changed current and
    # future history. This does not alter source data or create an ABM run.
    position = next(i for i, day in enumerate(dates) if day == date(2022, 6, 1))
    altered = returns[:position] + [10.0] * (len(returns) - position)
    no_lookahead = all(rolling_sigma_past(returns, position, w) == rolling_sigma_past(altered, position, w) for w in (10, 120))
    if not no_lookahead:
        raise ArithmeticError('Current/future returns affected the lagged estimator')
    return {'kind': 'illustration_of_estimator_on_one_real_history_not_an_ABM_result',
            'title_ru': 'Два окна оценки на одной истории S&P500',
            'start_date': rows[0]['date'], 'end_date': rows[-1]['date'], 'n_points': len(rows),
            'same_underlying_history': True, 'units': '% годовых', 'raw_units': 'annualized volatility fraction',
            'display_scale_from_raw': 100, 'annualization': 252, 'sample_sd_ddof': 1,
            'windows': [10, 120], 'current_day_return_excluded': True, 'no_lookahead_check_passed': no_lookahead,
            'formula': 'sigma_t(w) = sqrt(252) * sd(r[t-w:t], ddof=1); r_t excluded',
            'input_rule_ru': 'Доходности по последовательным доступным торговым ценам. Пропуски удаляются до расчёта; без заполнения, winsorization и floor. История2021 используется для начальных окон2022.',
            'date_convention_ru': 'Точка на дате t — оценка перед наблюдением доходности дня t. Последняя доступная доходность указана в information_through_date.',
            'current_return_note': 'current_day_return_percent is contextual only and is not an input to sigma on the same row.',
            'interpretation_ru': 'Иллюстрация реакции двух оценивателей на одну фиксированную реальную историю. Она не доказывает причинный эффект окна в ABM и не сравнивает два смоделированных рынка.',
            'rows': rows, 'source': {'source_id': 'fred_sp500', 'series_url': metadata['series_url'],
                                   'raw_sha256': FRED_SHA256}}


def build(root):
    root = Path(root).resolve()
    extension, mechanism, calibration = [read_json(root / name) for name in [EXTENSION, MECHANISM, CALIBRATION]]
    audit = read_json(root / AUDIT)
    metadata = read_json(root / RAW_METADATA)
    if extension['status'] != 'complete_followup' or extension['n_rows'] != 10560:
        raise ValueError('The complete frozen v0.4 follow-up is required')
    if mechanism['planned_runs'] != 2400 or mechanism['failed_runs'] != 0:
        raise ValueError('The complete mechanism ensemble is required')
    if calibration['status'] != 'complete' or calibration['recorded_runs'] != 1600 or calibration['failed_runs'] != 0:
        raise ValueError('The complete calibration ensemble is required')
    if not audit['passed'] or audit['failed_checks']:
        raise ValueError('Independent v0.5 audit is not passed')
    for relative in [MECHANISM, CALIBRATION]:
        if audit['input_sha256'][relative] != sha256(root / relative):
            raise ValueError('Scientific analysis changed after its independent audit')
    if mechanism['runs_csv_sha256'] != sha256(root / 'results/mechanism-v05/runs.csv'):
        raise ValueError('Mechanism CSV identity differs')
    if calibration['input_artifacts']['runs_sha256'] != sha256(root / 'results/calibration-ensemble-v05/runs.csv'):
        raise ValueError('Calibration CSV identity differs')
    # Old provenance uses absolute paths; resolve by its unambiguous project
    # suffix, retaining only portable relative paths in the presentation data.
    for relative in ['results/extension-v04/runs.csv', 'results/extension-v04/manifest.json',
                     'configs/extension_design.json', 'scripts/analyze_extension.py']:
        expected = [digest for name, digest in extension['input_sha256'].items() if name.endswith('/' + relative) or name == relative]
        if len(expected) != 1 or expected[0] != sha256(root / relative):
            raise ValueError('v0.4 source binding differs: ' + relative)
    sources = {}
    for source_id, relative, role in [
        ('extension_v04', EXTENSION, '500 new pairs per exposure; H1/H2/H3, descriptive means and simultaneous exposure effects'),
        ('extension_v04_runs', 'results/extension-v04/runs.csv', 'Recorded seed-paired H1/H2 chart observations; no new simulation'),
        ('mechanism_v05', MECHANISM, '200 blocks; four window effects and three simultaneous intervention contrasts'),
        ('calibration_v05', CALIBRATION, '10 frozen candidates; 40 train +40 validation +40 paired-window seed blocks'),
        ('independent_v05_audit', AUDIT, 'Independent computational arithmetic/provenance cross-check'),
        ('fred_sp500', RAW, 'One fixed historical price series for the estimator illustration'),
        ('fred_metadata', RAW_METADATA, 'Data provenance and download identity'),
        ('baseline_config', 'configs/baseline.json', 'Unchanged model configuration'),
        ('extension_design', 'configs/extension_design.json', 'Frozen v0.4 follow-up design'),
        ('mechanism_protocol', 'research/mechanism-protocol-v05.md', 'Frozen v0.5 intervention protocol'),
        ('calibration_protocol', 'research/calibration-protocol-v05.md', 'Frozen v0.5 candidate audit protocol')]:
        sources[source_id] = {'path': relative, 'sha256': sha256(root / relative), 'role': role}
    sources['fred_sp500'].update(provider=metadata['provider'], series=metadata['series'],
                                  series_url=metadata['series_url'], download_url=metadata['source_url'],
                                  downloaded_at_recorded=metadata['downloaded_at'], units=metadata['units'])
    evidence = {'schema_version': 'presentation-evidence-v0.6',
                'scientific_source_versions': ['v0.4', 'v0.5'], 'presentation_only': True,
                'new_market_simulations': 0, 'new_hypothesis_tests': 0,
                'generated_by': {'path': 'scripts/prepare_presentation_v06.py', 'sha256': sha256(__file__)},
                'sources': sources, 'primary_tests': primary_tests(extension),
                'primary_window_levels': window_levels(extension), 'exposure_effects': exposure_effects(extension),
                'primary_window_pairs': paired_window_points(root, extension),
                'mechanism': mechanism_effects(mechanism), 'calibration': calibration_evidence(calibration),
                'volatility_memory_illustration': historical_illustration(root, metadata),
                'global_notes_ru': [
                    'Данные предназначены для редактируемых графиков; научные оценки не пересчитаны и не переотобраны.',
                    'Процент уровня волатильности, процентный пункт разности и относительное процентное изменение — разные величины.',
                    'Индивидуальные, одновременные и описательные интервалы имеют разные области покрытия; подписи сохранены в каждом разделе.',
                    'При underflow p-value используйте поле display, а не ноль. Holm относится только к семейству H1–H3.',
                    'Пример2022 показывает поведение оценивателя на реальном ряду. Все ABM-эффекты представлены отдельно.',
                    'Новые simulation-seeds не превращают уже просмотренные исторические данные в независимый holdout.']}
    # Strict JSON disallows NaN/Infinity and makes accidental malformed chart
    # data fail here rather than silently rendering a missing point.
    json.dumps(evidence, allow_nan=False)
    return evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    try:
        evidence = build(args.project)
        destination = args.out or args.project / 'presentation/evidence.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(evidence, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    except (ValueError, KeyError, OSError, ArithmeticError) as error:
        print('Presentation evidence not generated: ' + str(error), file=sys.stderr)
        return 2
    print(json.dumps({'output': str(destination), 'primary_tests': len(evidence['primary_tests']['rows']),
                      'exposure_effects': len(evidence['exposure_effects']['rows']),
                      'mechanism_contrasts': len(evidence['mechanism']['primary_contrasts']),
                      'calibration_candidates': len(evidence['calibration']['candidate_effects']),
                      'historical_illustration_points': evidence['volatility_memory_illustration']['n_points'],
                      'new_market_simulations': 0}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
