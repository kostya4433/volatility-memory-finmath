#!/usr/bin/env python3
"""Read-only presentation evidence and optional editable-PPTX audit for v0.7.

Default uses committed JSON, CSV and formula assets only. --pptx additionally
checks every native chart/cache/workbook, notes, formula pictures and numerical
labels. It never simulates, refits, renders, or changes the presentation.
The v0.6 module supplies generic OOXML readers only; its frozen-report release
gate is not called. Research arithmetic is independently checked by the separate
audit_precision_research_v07.py. Original AI-assisted implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import math
from pathlib import Path
import re
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_presentation_v06 as oo

ROOT = Path(__file__).resolve().parents[1]
INPUTS = {'legacy': 'presentation/evidence.json', 'precision': 'results/precision-v07/analysis.json',
          'timing': 'results/timing-v07/analysis.json', 'adequacy': 'results/adequacy-v07/analysis.json',
          'horizons': 'results/horizons-v07/analysis.json'}
FAMILY = {'precision': ['S0', 'S1', 'R0', 'R1', 'I'], 'timing': ['T_own', 'T_donor', 'T_interaction']}
FORMULAS = {
    'delta_before': r'\Delta = 0{,}50', 'delta_after': r'\Delta = 0{,}60', 'hedge': r'H=q\Delta',
    'delta': r'\Delta=\Phi(d_1),\qquad H=q\Delta',
    'd1': r'd_1=\frac{\ln(S/K)+(r_f+\sigma^2/2)\tau}{\sigma\sqrt{\tau}}',
    'rolling': r'\widehat{\sigma}_t(w)=\sqrt{252}\,\mathrm{sd}(r_{t-w+1},\ldots,r_t)',
    'return': r'r_t=\ln(S_t/S_{t-1})', 'window_difference': r'D_{ab}=V_{10,ab}-V_{120,ab}',
    'S0': r'S_0=D_{10}-D_{00}', 'S1': r'S_1=D_{11}-D_{01}',
    'R0': r'R_0=D_{01}-D_{00}', 'R1': r'R_1=D_{11}-D_{10}',
    'interaction': r'I=S_1-S_0=R_1-R_0',
    'decomposition': r'r_t=r_t^{\mathrm{background}}+r_t^{\mathrm{hedge}}',
    'gate': r'|\overline{m}-m_{\mathrm{data}}|+t\,\mathrm{MCSE}\leq 2s_m',
    'acf_gate': r'|\overline{\mathrm{ACF}(r)}|+t\,\mathrm{MCSE}\leq 0.10',
    'timing': r'T=D_{\mathrm{start}}-D_{\mathrm{post}}',
    'horizon': r'V_h=\sqrt{252/h}\,\mathrm{sd}\!\left(\sum_{j=1}^{h}r_j\right)'}
FORMULA_LOCATIONS = {2: ['delta_before', 'delta_after'],
                     15: ['window_difference', 'S0', 'S1', 'R0', 'R1', 'interaction'],
                     17: ['timing'], 18: ['horizon'], 19: ['delta', 'd1', 'rolling', 'return'],
                     20: ['decomposition'], 21: ['gate', 'acf_gate']}


def load(path):
    return json.loads(Path(path).read_text())


def normalized(text):
    return ' '.join(text.split())


def scaled_estimate(audit, label, estimate):
    audit.vector(label + '.percentage_points',
                 [estimate['estimate_percentage_points'], estimate['standard_error_percentage_points'],
                  *estimate['interval_percentage_points']],
                 [100 * estimate['estimate'], 100 * estimate['standard_error'],
                  *[100 * x for x in estimate['interval']]])


def validate_content(content, audit):
    slides = content['slides']
    audit.equal('content.count', len(slides), 22)
    audit.equal('content.main_count', content['main_slide_count'], 13)
    audit.equal('content.backup_count', content['backup_slide_count'], 9)
    audit.equal('content.declared_seconds', content['main_duration_seconds'], 600)
    audit.equal('content.actual_seconds', sum(s['duration_seconds'] for s in slides), 600)
    audit.equal('content.slide_sequence', [s['number'] for s in slides], list(range(1, 23)))
    for i, slide in enumerate(slides, 1):
        audit.equal(f'content.slide{i}.kind', slide['kind'], 'main' if i <= 13 else 'backup')
        audit.check(f'content.slide{i}.duration', slide['duration_seconds'] > 0 if i <= 13 else slide['duration_seconds'] == 0)
        audit.check(f'content.slide{i}.notes', len(slide['speaker_notes'].strip()) >= 80)
        audit.check(f'content.slide{i}.sources', bool(slide['source_ids']) and
                    all(k in content['sources'] for k in slide['source_ids']))
    # These are explicit scientific scope guards, not a general language proof.
    guards = {3: ['не утверждаем', 'конечного окна'], 6: ['не является нетронутой'],
              7: ['процентного пункта', 'относительно длинного окна', '500 пар',
                  'конкретного дилера', 'обычные сделки других дилеров', 'знаменатель включает все 2000 дней'],
              10: ['семьи пяти', 'включает оба знака', 'не доказательство'],
              11: ['отдельных модельных историй', 'не точность их среднего'],
              12: ['Исполнение сделки осталось прежним', 'сходимость по шагу времени не доказаны'],
              14: ['не доказывает строгую монотонность'],
              16: ['800', 'отдельно от прежних 200'],
              17: ['только в этой вторичной семье', 'охват всех исследований не заявляется'],
              18: ['прежних 500 пар', 'не независимое повторение H1'],
              20: ['проверка реализации, не доказательство реалистичности'],
              21: ['не правило зачёта курса', 'не доказательство']}
    for number, phrases in guards.items():
        note = normalized(slides[number - 1]['speaker_notes']).lower()
        for phrase in phrases:
            audit.check(f'content.slide{number}.scope.{phrase}', phrase.lower() in note)
    note_sources = [content['sources'][k] for k in slides[21]['source_ids']]
    urls = {s.get('external_url') for s in note_sources}
    for suffix in ('10.1111/1467-9965.00036', 'PMC6492164', 'RomanoWolf2005.pdf'):
        audit.check('content.literature_link.' + suffix, any(suffix.lower() in (url or '').lower() for url in urls))


def check_legacy_sources(root, legacy, audit, skipped):
    archived = load(root / 'research/archive/v0.5.1/release_manifest.json')
    audit.equal('legacy.evidence_preserved_from_v051', oo.sha256(root / INPUTS['legacy']),
                archived['artifact_sha256'][INPUTS['legacy']])
    for label, source in legacy['sources'].items():
        path = root / source['path']
        if source['path'] == 'data/raw/sp500.csv' and not path.exists():
            skipped.append('Original FRED CSV absent; frozen displayed series and metadata remain checked.')
            continue
        audit.equal('legacy.source.' + label, oo.sha256(path), source['sha256'])
    raw = load(root / INPUTS['legacy'])
    audit.check('legacy.complete_frozen_adapter', legacy == raw)
    primary = load(root / 'results/extension-v04/analysis.json')['replication']
    for row in legacy['primary_tests']['rows']:
        original = primary['tests'][row['id']]
        audit.vector('legacy.' + row['id'] + '.source_and_scale',
                     [row['estimate_raw'], row['standard_error_raw'], row['estimate'], row['standard_error']],
                     [original['effect_size'], original['standard_error'],
                      100 * original['effect_size'], 100 * original['standard_error']])
        audit.vector('legacy.' + row['id'] + '.individual_t_interval', row['ci95_t_hc3'],
                     [100 * x for x in original['confidence_interval']])
        audit.vector('legacy.' + row['id'] + '.bootstrap_units', row['ci95_bootstrap_t'],
                     [100 * x for x in original['studentized_bootstrap']['confidence_interval']])
        audit.vector('legacy.' + row['id'] + '.bootstrap_raw_source', row['ci95_bootstrap_t_raw'],
                     original['studentized_bootstrap']['confidence_interval'])
        audit.equal('legacy.' + row['id'] + '.holm_decision', row['reject_h0_holm'], original['reject_h0_holm'])
        audit.equal('legacy.' + row['id'] + '.display_scale', row['display_scale_from_raw'], 100)
        if row['id'] != 'H3':
            means = primary['practical_effects'][row['id']]
            audit.vector('legacy.' + row['id'] + '.means_and_relative_change',
                         [row['short_mean'], row['long_mean'], row['relative_change_percent']],
                         [100 * means['short_mean'], 100 * means['long_mean'],
                          100 * (means['short_mean'] / means['long_mean'] - 1)])
    for row, original in zip(legacy['exposure_effects']['rows'], primary['simultaneous_exposure_intervals']['intervals']):
        audit.vector('legacy.exposure.' + str(row['exposure']),
                     [row['exposure'], row['estimate'], *row['ci95_simultaneous']],
                     [float(original['label']), 100 * original['estimate'],
                      *[100 * x for x in original['confidence_interval']]])
        audit.equal('legacy.exposure_pair_count', row['n_pairs'], 500)
    calibration = load(root / 'results/calibration-ensemble-v05/analysis.json')
    candidates = {int(r['candidate_id']): r for r in calibration['candidates']}
    audit.equal('legacy.all_candidate_ids', sorted(r['candidate_id'] for r in legacy['calibration']['candidate_effects']), sorted(candidates))
    for row in legacy['calibration']['candidate_effects']:
        original = candidates[int(row['candidate_id'])]['effects']['volatility_difference']
        effect = row['volatility_difference']
        audit.vector('legacy.candidate.' + str(row['candidate_id']),
                     [effect['estimate'], *effect['ci95']],
                     [100 * original['mean'], *[100 * x for x in original['mean_ci95']]])
        audit.equal('legacy.candidate_n', row['n_pairs'], 40)


def check_evidence(root, evidence, content, audit):
    skipped = []
    audit.equal('evidence.presentation_only', evidence['presentation_only'], True)
    audit.equal('evidence.no_new_market_runs', evidence['new_market_simulations'], 0)
    audit.equal('evidence.no_new_hypothesis_tests', evidence['new_hypothesis_tests'], 0)
    audit.equal('evidence.bound_sources', sorted(evidence['source_sha256']), sorted(INPUTS.values()))
    for label, relative in INPUTS.items():
        audit.equal('evidence.sha.' + label, oo.sha256(root / relative), evidence['source_sha256'][relative])
        audit.check('evidence.entire_copy.' + label, evidence[label] == load(root / relative))
    canonical_audit = load(root / 'results/verification/research-v07-audit.json')
    audit.check('evidence.independent_audit_exact_copy', evidence['independent_audit'] == canonical_audit)
    audit.check('evidence.full_independent_audit_passed', canonical_audit['passed'] and
                canonical_audit['audit_mode'] == 'csv_statistics_and_all_saved_paths' and
                canonical_audit['requested_section'] == 'all' and not canonical_audit['failures'])
    for study, count in [('precision', 9600), ('timing', 3600)]:
        section = canonical_audit['sections'][study]
        audit.equal('evidence.independently_checked_paths.' + study, section['paths_checked'], count)
        a = evidence[study]
        audit.equal(study + '.family', a['family'], FAMILY[study])
        audit.equal(study + '.n', a['n_seed_blocks'], 800 if study == 'precision' else 400)
        audit.equal(study + '.bootstrap_budget', a['bootstrap_repetitions'], 50000)
        for name, estimate in a['estimates'].items():
            scaled_estimate(audit, study + '.' + name, estimate)
            audit.equal(study + '.' + name + '.interval_family', estimate['interval_scope'],
                        'simultaneous_family_of_' + str(len(FAMILY[study])))
        for name, estimate in a['descriptive_D'].items():
            scaled_estimate(audit, study + '.' + name, estimate)
            audit.equal(study + '.' + name + '.individual_scope', estimate['interval_scope'], 'individual_descriptive_t_not_joint')
    for name in ('S1', 'I'):
        lo, hi = evidence['precision']['estimates'][name]['interval']
        audit.check('claims.' + name + '.unresolved_sign', lo < 0 < hi)
    for name in ('R0', 'R1'):
        audit.check('claims.' + name + '.positive', evidence['precision']['estimates'][name]['interval'][0] > 0)
    audit.check('claims.S0.negative', evidence['precision']['estimates']['S0']['interval'][1] < 0)
    audit.check('claims.timing_own.negative_change', evidence['timing']['estimates']['T_own']['interval'][1] < 0)
    lo, hi = evidence['timing']['descriptive_D']['D_start_own']['interval']
    audit.check('claims.timing_start_not_zero_proof', lo < 0 < hi)
    adequacy = evidence['adequacy']
    for metric in ('realized_volatility', 'excess_kurtosis', 'abs_acf_1_5'):
        v = adequacy['model']['baseline500']['50']['train']['moments'][metric]
        audit.equal('adequacy.' + metric + '.paths', v['n'], 500)
        audit.equal('adequacy.' + metric + '.individual_range_probability', v['range_probability'], .95)
        audit.equal('adequacy.' + metric + '.individual_quantiles', v['range_quantiles'], [.025, .975])
        if metric != 'realized_volatility':
            audit.check('claims.adequacy.' + metric + '.underestimated', v['individual_range'][1] < adequacy['empirical']['train']['moments'][metric])
    check_legacy_sources(root, evidence['legacy'], audit, skipped)
    validate_content(content, audit)
    for key, source in content['sources'].items():
        if source.get('path'):
            audit.check('content.source_exists.' + key, (root / source['path']).is_file())
    return skipped


def check_formula_assets(root, audit):
    folder = root / 'presentation/math-v07'
    sources = load(folder / 'sources.json')
    audit.equal('formulas.names', sorted(sources), sorted(FORMULAS))
    hashes = {}
    for name, expression in FORMULAS.items():
        audit.equal('formulas.' + name + '.latex', sources[name]['latex'], expression)
        svg, png = folder / (name + '.svg'), folder / (name + '.png')
        audit.check('formulas.' + name + '.svg_contains_source', expression in html.unescape(svg.read_text()))
        data = png.read_bytes()
        audit.check('formulas.' + name + '.png', data.startswith(b'\x89PNG\r\n\x1a\n') and len(data) > 500)
        for path in (svg, png):
            hashes[str(path.relative_to(root))] = oo.sha256(path)
    return hashes


def forest_expected(rows):
    result = {}
    for i, (name, value, bounds) in enumerate(rows):
        y = len(rows) - i
        result[name + ' interval'] = {'xVal': bounds, 'yVal': [y, y]}
        result[name] = {'xVal': [value], 'yVal': [y]}
    result['Ноль'] = {'xVal': [0, 0], 'yVal': [.5, len(rows) + .5]}
    return result


def expected_charts(evidence):
    legacy = oo.expected_charts(evidence['legacy'])
    result = {3: legacy[3], 14: legacy[14]}
    p = evidence['precision']['estimates']
    t = evidence['timing']['estimates']
    result[10] = [forest_expected([(label, p[name]['estimate_percentage_points'], p[name]['interval_percentage_points'])
                                  for name, label in [('R1', 'Координация заявок'), ('S1', 'Оценка дилера')]])]
    result[16] = [forest_expected([(name, p[name]['estimate_percentage_points'], p[name]['interval_percentage_points'])
                                  for name in FAMILY['precision']])]
    result[17] = [forest_expected([(name, t[name]['estimate_percentage_points'], t[name]['interval_percentage_points'])
                                  for name in FAMILY['timing']])]
    result[18] = [forest_expected([(str(row['horizon']) + ' дн.', row['mean_difference_pp'],
                                   [row['lower_joint95_pp'], row['upper_joint95_pp']])
                                  for row in evidence['horizons']['estimates']])]
    result[11] = []
    for metric, scale in [('realized_volatility', 100), ('excess_kurtosis', 1), ('abs_acf_1_5', 1)]:
        model = evidence['adequacy']['model']['baseline500']['50']['train']['moments'][metric]
        historical = evidence['adequacy']['empirical']['train']['moments'][metric]
        result[11].append({'Центральные 95% модельных историй': {'xVal': [1, 1], 'yVal': [scale * v for v in model['individual_range']]},
                           'Медиана модели': {'xVal': [1], 'yVal': [scale * model['median']]},
                           'Историческая выборка': {'xVal': [2], 'yVal': [scale * historical]}})
    return result


def main_fmt(value, decimals=3, signed=False):
    return (('+' if value > 0 else '') if signed else '') + f'{value:.{decimals}f}'.replace('.', ',')


def main_ci(bounds, decimals=3):
    return '[' + '; '.join(main_fmt(v, decimals) for v in bounds) + ']'


def check_labels(slides, evidence, audit):
    legacy = {row['id']: row for row in evidence['legacy']['primary_tests']['rows']}
    p, t = evidence['precision'], evidence['timing']
    h1, h2, h3 = [legacy[name] for name in ('H1', 'H2', 'H3')]
    labels = {(7, 'Window levels'): f"10 дней: {main_fmt(h1['short_mean'], 2)}%      120 дней: {main_fmt(h1['long_mean'], 2)}%",
              (7, 'H1 value'): main_fmt(h1['estimate'], signed=True) + ' п.п.',
              (7, 'H1 interval'): '95% интервал: ' + main_ci(h1['ci95_bootstrap_t']) + ' п.п.',
              (7, 'H2 estimate'): main_fmt(h2['relative_change_percent'], 2, True) + '%',
              (7, 'H2 units'): 'к окну 120 дней;\nобычные перестройки',
              (7, 'H3 estimate'): main_fmt(h3['estimate'], signed=True),
              (7, 'H3 units'): 'п.п. на единицу e\n95% ДИ ' + main_ci(h3['ci95_bootstrap_t']),
              (12, 'Timing paired result'): 'Парное изменение: ' + main_fmt(t['estimates']['T_own']['estimate_percentage_points'], signed=True) + ' п.п.',
              (12, 'Timing interval'): '95% интервал ' + main_ci(t['estimates']['T_own']['interval_percentage_points']),
              (14, 'H3 slope'): oo.fmt(h3['estimate'], signed=True),
              (14, 'H3 slope interval'): 'п.п. на +1 к e\n95% ' + oo.interval(h3['ci95_bootstrap_t']),
              (19, 'Past information'): 't — последнее закрытие перед новым шагом.\nБерём w завершённых доходностей'}
    for i, name in enumerate(('R1', 'S1')):
        v = p['estimates'][name]
        labels[10, f'Channel result {i}'] = main_fmt(v['estimate_percentage_points'], signed=True) + '  ' + main_ci(v['interval_percentage_points'])
    for i, name in enumerate(('D_post_background_own', 'D_start_own')):
        labels[12, f'Window effect {i}'] = main_fmt(t['descriptive_D'][name]['estimate_percentage_points'], signed=True)
    for number, study, names, prefix in [(16, p, FAMILY['precision'], 'Interval'), (17, t, FAMILY['timing'], 'Timing interval')]:
        for i, name in enumerate(names):
            v = study['estimates'][name]
            labels[number, f'{prefix} {i}'] = oo.fmt(v['estimate_percentage_points'], 4, True) + '\n' + oo.interval(v['interval_percentage_points'], 4)
    for i, v in enumerate(evidence['horizons']['estimates']):
        labels[18, f'Horizon values {i}'] = oo.fmt(v['mean_difference_pp'], 3, True) + ' п.п.\n' + oo.interval([v['lower_joint95_pp'], v['upper_joint95_pp']], 3)
    for (number, name), expected in labels.items():
        audit.equal(f'labels.slide{number}.{name}', oo.shape_texts(slides[number]).get(name), expected)
    names = {'D00': 'D₀₀', 'D01': 'D₀₁', 'D10': 'D₁₀', 'D11': 'D₁₁'}
    def cell(name):
        v = p['descriptive_D'][name]
        return names[name] + '  ' + oo.fmt(v['estimate_percentage_points'], 4, True) + '\n' + oo.interval(v['interval_percentage_points'], 4)
    tables = {15: [['Источник σ / ρ', 'ρ внешняя', 'ρ своя'], ['σ внешняя', cell('D00'), cell('D01')], ['σ своя', cell('D10'), cell('D11')]],
              21: [['ID', 'Эффект, п.п.', 'Отдельный 95% ДИ', 'Train / valid.']]}
    for row in evidence['legacy']['calibration']['candidate_effects']:
        v = row['volatility_difference']
        tables[21].append([str(row['candidate_id']) + ('*' if row['is_baseline'] else ''), oo.fmt(v['estimate'], 5, True),
                           oo.interval(v['ci95'], 4), ('да' if row['train_gate_passed'] else 'нет') + ' / ' + ('да' if row['validation_gate_passed'] else 'нет')])
    for number, expected in tables.items():
        actual = slides[number].findall('.//a:tbl', oo.NS)
        audit.equal(f'tables.slide{number}.count', len(actual), 1)
        if len(actual) == 1:
            audit.equal(f'tables.slide{number}.numbers', oo.table_values(actual[0]), expected)
    return len(labels)


def check_deck(root, deck, evidence, content, audit):
    chart_checks, chart_map, attached_books = [], {}, []
    formula_hashes = {oo.sha256(root / 'presentation/math-v07' / (name + '.png')): name for name in FORMULAS}
    missing_formula_alt = []
    with zipfile.ZipFile(deck) as package:
        names = package.namelist()
        deck_rels = oo.relationships(package, 'ppt/presentation.xml')
        sequence = [oo.resolve('ppt/presentation.xml', deck_rels[n.get(oo.REL_ID)]['Target'])
                    for n in oo.xml(package, 'ppt/presentation.xml').findall('p:sldIdLst/p:sldId', oo.NS)]
        audit.equal('pptx.slides', len(sequence), 22)
        slides = {n: oo.xml(package, part) for n, part in enumerate(sequence, 1)}
        note_parts = [name for name in names if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml', name)]
        chart_parts = [name for name in names if re.search(r'/chart\d+\.xml$', name)]
        book_parts = [name for name in names if name.endswith('.xlsx')]
        attached_notes, referenced_charts = [], []
        for number, part in enumerate(sequence, 1):
            slide = slides[number]
            rels = oo.relationships(package, part)
            notes = [oo.resolve(part, r['Target']) for r in rels.values() if r['Type'].endswith('/notesSlide')]
            audit.equal(f'pptx.slide{number}.attached_notes', len(notes), 1)
            attached_notes += notes
            if len(notes) == 1:
                text = normalized(' '.join(t.text or '' for t in oo.xml(package, notes[0]).findall('.//a:t', oo.NS)))
                record = content['slides'][number - 1]
                audit.check(f'pptx.slide{number}.full_speaker_notes', normalized(record['speaker_notes']) in text)
                for source_id in record['source_ids']:
                    source = content['sources'][source_id]
                    for key in ('path', 'external_url'):
                        if source.get(key):
                            audit.check(f'pptx.slide{number}.source.{source_id}.{key}', source[key] in text)
            title = oo.shape_texts(slide).get('Title', '')
            audit.equal(f'pptx.slide{number}.title', normalized(title), normalized(content['slides'][number - 1]['title']))
            paths = [oo.resolve(part, rels[node.get(oo.REL_ID)]['Target']) for node in slide.findall('.//c:chart', oo.NS)]
            if paths:
                chart_map[number] = paths
                referenced_charts += paths
            expected_formulas = FORMULA_LOCATIONS.get(number, [])
            found_formulas = []
            for picture in slide.findall('.//p:pic', oo.NS):
                props = picture.find('p:nvPicPr/p:cNvPr', oo.NS)
                name = props.get('name', '')
                blip = picture.find('.//a:blip', oo.NS)
                relationship = rels[blip.get('{' + oo.NS['r'] + '}embed')]
                embedded = package.read(oo.resolve(part, relationship['Target']))
                digest = hashlib.sha256(embedded).hexdigest()
                formula = formula_hashes.get(digest)
                if formula is None and (name.startswith('Formula ') or name.startswith('Equation ')):
                    formula = name.split(' ', 1)[1]
                if formula is None:
                    continue
                found_formulas.append(formula)
                if props.get('descr'):
                    audit.equal(f'pptx.slide{number}.formula.{formula}.alt', props.get('descr'), FORMULAS.get(formula))
                else:
                    missing_formula_alt.append({'slide': number, 'formula': formula})
                audit.equal(f'pptx.slide{number}.formula.{formula}.asset', hashlib.sha256(embedded).hexdigest(),
                            oo.sha256(root / 'presentation/math-v07' / (formula + '.png')))
            audit.equal(f'pptx.slide{number}.formula_locations', sorted(found_formulas), sorted(expected_formulas))
        audit.equal('pptx.all_notes_once', sorted(attached_notes), sorted(note_parts))
        audit.equal('pptx.all_charts_once', sorted(referenced_charts), sorted(chart_parts))
        expected = expected_charts(evidence)
        audit.equal('pptx.chart_locations', {k: len(v) for k, v in chart_map.items()}, {k: len(v) for k, v in expected.items()})
        for number, groups in expected.items():
            for index, desired in enumerate(groups):
                part = chart_map[number][index]
                chart = oo.xml(package, part)
                types = [n.tag.rsplit('}', 1)[-1] for n in chart.find('c:chart/c:plotArea', oo.NS) if n.tag.endswith('Chart')]
                audit.equal(f'pptx.slide{number}.chart{index}.type', types, ['lineChart' if number == 3 else 'scatterChart'])
                series = oo.series_data(chart)
                audit.equal(f'pptx.slide{number}.chart{index}.series_names', sorted(x['name'] for x in series), sorted(desired))
                book_part = oo.workbook_for_chart(package, part, chart)
                attached_books.append(book_part)
                with zipfile.ZipFile(io.BytesIO(package.read(book_part))) as book:
                    audit.equal('workbook.no_external_dependencies.' + book_part, oo.external_workbook_dependencies(book), [])
                    sheets = oo.worksheet_cells(book)
                    for row in series:
                        wanted = desired[row['name']]
                        audit.equal('chart.fields.' + part + '/' + row['name'], sorted(row['fields']), sorted(wanted))
                        for kind, field in row['fields'].items():
                            label = f'chart.slide{number}.panel{index}.{row["name"]}.{kind}'
                            audit.vector(label + '.cache_vs_source', field['values'], wanted[kind])
                            cells = oo.range_values(sheets, field['formula'])
                            audit.vector(label + '.workbook_vs_source', cells, wanted[kind])
                            audit.vector(label + '.workbook_vs_cache', cells, field['values'])
                chart_checks.append({'slide': number, 'panel': index, 'chart': part, 'workbook': book_part, 'series': len(series)})
        audit.equal('pptx.all_workbooks_once', sorted(attached_books), sorted(book_parts))
        label_count = check_labels(slides, evidence, audit)
        media = oo.audit_media(package, slides, audit)
        return {'counts': {'slides': len(slides), 'notes': len(note_parts), 'charts': len(chart_parts),
                           'embedded_workbooks': len(book_parts), 'formulas_used': sum(map(len, FORMULA_LOCATIONS.values())),
                           'exact_scientific_labels': label_count},
                'chart_checks': chart_checks, 'media': media, 'slide_chart_map': chart_map,
                'equation_alt_text_missing': missing_formula_alt}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT)
    parser.add_argument('--pptx', type=Path, help='Also verify a final native deck and embedded workbook data')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    root = args.project.resolve()
    audit, result, input_hashes = oo.Audit(), {}, {}
    try:
        evidence = load(root / 'presentation/evidence-v07.json')
        content = load(root / 'docs/presentation-content-v07.json')
        result['optional_skips'] = check_evidence(root, evidence, content, audit)
        input_hashes.update(check_formula_assets(root, audit))
        if args.pptx:
            deck = args.pptx.resolve()
            result.update(check_deck(root, deck, evidence, content, audit))
            input_hashes[str(deck)] = oo.sha256(deck)
        for path in ['presentation/evidence-v07.json', 'docs/presentation-content-v07.json',
                     'presentation/math-v07/sources.json', 'scripts/audit_presentation_v07.py',
                     'scripts/audit_presentation_v06.py', *INPUTS.values()]:
            input_hashes[path] = oo.sha256(root / path)
    except Exception as error:
        audit.check('audit.execution_completed', False, error=type(error).__name__ + ': ' + str(error))
    failed = [check for check in audit.checks if not check['passed']]
    result.update(schema_version=1, passed=not failed, status='passed' if not failed else 'failed',
                  audit_mode='source_and_native_pptx' if args.pptx else 'portable_source_evidence',
                  checks=audit.checks, check_count=len(audit.checks), numeric_comparisons=audit.numeric_comparisons,
                  maximum_absolute_numeric_error=audit.max_absolute_error, failed_checks=failed,
                  input_sha256=input_hashes,
                  limitations=['Read-only computational consistency audit; visual rendering and audience comprehension require separate inspection.',
                               'Chart data allow absolute rounding error 1e-10 in displayed units for Excel compatibility; frozen evidence remains full precision.',
                               'The v0.6 OOXML reader is reused, but the old frozen-report hash gate is not run.',
                               'No assertions that distinct confidence-interval families jointly cover all research results.'])
    output = args.out or root / 'results/verification/presentation-data-v07.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({k: result[k] for k in ['passed', 'audit_mode', 'check_count', 'numeric_comparisons',
                                         'maximum_absolute_numeric_error', 'failed_checks']}, ensure_ascii=False))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
