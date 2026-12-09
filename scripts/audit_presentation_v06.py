#!/usr/bin/env python3
"""Read-only numerical/OOXML audit of the final editable v0.6 presentation.

Compares every native chart series, its embedded workbook range, selected exact
rounded labels and numerical backup tables with presentation/evidence.json.
Also checks the immutable v0.5 report/engine hashes. No rendering, rewriting,
economic simulation, inference, or Office application automation is performed.
Original AI-assisted implementation, OpenAI tools.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import posixpath
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NS = {'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
      'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
      'c': 'http://schemas.openxmlformats.org/drawingml/2006/chart',
      'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
      'rel': 'http://schemas.openxmlformats.org/package/2006/relationships',
      's': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
REL_ID = '{' + NS['r'] + '}id'
TOLERANCE = 1e-10


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_read(path):
    return json.loads(Path(path).read_text())


def xml(package, name):
    return ET.fromstring(package.read(name))


def relationship_part(part):
    return posixpath.join(posixpath.dirname(part), '_rels', posixpath.basename(part) + '.rels')


def resolve(part, target):
    return posixpath.normpath(target.lstrip('/') if target.startswith('/')
                             else posixpath.join(posixpath.dirname(part), target))


def relationships(package, part):
    name = relationship_part(part)
    if name not in package.namelist():
        return {}
    return {entry.attrib['Id']: dict(entry.attrib) for entry in xml(package, name)}


class Audit:
    def __init__(self):
        self.checks = []
        self.numeric_comparisons = 0
        self.max_absolute_error = 0.0

    def check(self, name, passed, **details):
        self.checks.append({'name': name, 'passed': bool(passed), **details})

    def equal(self, name, observed, expected):
        self.check(name, observed == expected, **({} if observed == expected else {'observed': observed, 'expected': expected}))

    def vector(self, name, observed, expected):
        errors, differences = [], []
        if len(observed) != len(expected):
            self.check(name, False, observed_length=len(observed), expected_length=len(expected))
            return
        for i, (actual, wanted) in enumerate(zip(observed, expected)):
            if isinstance(wanted, (int, float)) and not isinstance(wanted, bool):
                self.numeric_comparisons += 1
                try:
                    number = float(actual)
                    difference = abs(number - wanted)
                    if not math.isfinite(number) or not math.isfinite(wanted):
                        raise ValueError('Nonfinite coordinate')
                    differences.append(difference)
                    self.max_absolute_error = max(self.max_absolute_error, difference)
                    if difference > TOLERANCE:
                        errors.append({'index': i, 'observed': number, 'expected': wanted, 'absolute_error': difference})
                except (TypeError, ValueError):
                    errors.append({'index': i, 'observed': repr(actual), 'expected': wanted})
            elif actual != wanted:
                errors.append({'index': i, 'observed': actual, 'expected': wanted})
        self.check(name, not errors, values=len(expected), maximum_absolute_error=max(differences, default=0.0),
                   mismatch_count=len(errors), mismatches=errors[:8])


def series_data(chart):
    result = []
    for series in chart.findall('.//c:ser', NS):
        title = series.find('c:tx', NS)
        title_values = title.findall('.//c:v', NS) if title is not None else []
        if len(title_values) != 1:
            raise ValueError('Each chart series must have one explicit name')
        record = {'name': title_values[0].text, 'fields': {}}
        for kind in ['cat', 'val', 'xVal', 'yVal']:
            field = series.find('c:' + kind, NS)
            if field is None:
                continue
            cache = field.find('.//c:numCache', NS)
            numeric = cache is not None
            if cache is None:
                cache = field.find('.//c:strCache', NS)
            if cache is None:
                raise ValueError('Missing editable chart cache: ' + record['name'] + '/' + kind)
            declared = int(cache.find('c:ptCount', NS).get('val'))
            points = cache.findall('c:pt', NS)
            indices = [int(point.get('idx')) for point in points]
            if len(points) != declared or sorted(indices) != list(range(declared)):
                raise ValueError('Chart cache has missing/duplicate point indices')
            values = [point.find('c:v', NS).text for point in sorted(points, key=lambda x: int(x.get('idx')))]
            values = [float(value) for value in values] if numeric else values
            formulas = field.findall('.//c:f', NS)
            if len(formulas) != 1:
                raise ValueError('Each chart vector must reference one embedded workbook range')
            record['fields'][kind] = {'values': values, 'formula': formulas[0].text}
        result.append(record)
    if len({item['name'] for item in result}) != len(result):
        raise ValueError('Ambiguous duplicate chart series names')
    return result


def worksheet_cells(book):
    workbook = xml(book, 'xl/workbook.xml')
    rels = relationships(book, 'xl/workbook.xml')
    strings = []
    if 'xl/sharedStrings.xml' in book.namelist():
        strings = [''.join(item.itertext()) for item in xml(book, 'xl/sharedStrings.xml')]
    sheets = {}
    for sheet in workbook.findall('s:sheets/s:sheet', NS):
        relation = rels[sheet.get(REL_ID)]
        if relation.get('TargetMode') == 'External':
            raise ValueError('External workbook sheet link')
        path = resolve('xl/workbook.xml', relation['Target'])
        cells = {}
        for cell in xml(book, path).findall('.//s:c', NS):
            kind = cell.get('t', 'n')
            raw = cell.find('s:v', NS)
            if kind == 'inlineStr':
                value = ''.join(t.text or '' for t in cell.findall('.//s:t', NS))
            elif kind == 's':
                value = strings[int(raw.text)]
            elif raw is None:
                value = None
            elif kind in ('str', 'e'):
                value = raw.text
            else:
                value = float(raw.text)
            cells[cell.get('r')] = value
        sheets[sheet.get('name')] = cells
    return sheets


def range_values(sheets, formula):
    if '[' in formula or ']' in formula or '!' not in formula:
        raise ValueError('External or invalid workbook range: ' + formula)
    sheet, bounds = formula.rsplit('!', 1)
    sheet = sheet[1:-1].replace("''", "'") if sheet.startswith("'") and sheet.endswith("'") else sheet
    bounds = bounds.replace('$', '')
    match = re.fullmatch(r'([A-Z]+)(\d+):([A-Z]+)(\d+)', bounds)
    if not match or match[1] != match[3]:
        raise ValueError('Expected a finite vertical worksheet range: ' + formula)
    return [sheets[sheet].get(match[1] + str(row)) for row in range(int(match[2]), int(match[4]) + 1)]


def workbook_for_chart(package, chart_path, chart):
    node = chart.find('c:externalData', NS)
    if node is None:
        raise ValueError('Native chart has no embedded editable workbook')
    relation = relationships(package, chart_path)[node.get(REL_ID)]
    if relation.get('TargetMode') == 'External' or not relation['Type'].endswith('/package'):
        raise ValueError('Chart workbook is external or not a package relationship')
    name = resolve(chart_path, relation['Target'])
    if not name.endswith('.xlsx') or name not in package.namelist():
        raise ValueError('Missing embedded XLSX: ' + name)
    return name


def external_workbook_dependencies(book):
    bad = [name for name in book.namelist() if name.startswith('xl/externalLinks/')]
    for part in book.namelist():
        if part.endswith('.rels'):
            for entry in xml(book, part):
                if entry.get('TargetMode') == 'External' and not entry.get('Type', '').endswith('/hyperlink'):
                    bad.append(part + ' → ' + entry.get('Target', ''))
    return bad


def expected_charts(evidence):
    history = evidence['volatility_memory_illustration']['rows']
    memory = {'10 дней': {'cat': [row['date'] for row in history], 'val': [row['sigma_10_percent'] for row in history]},
              '120 дней': {'cat': [row['date'] for row in history], 'val': [row['sigma_120_percent'] for row in history]}}
    contrasts = {row['id']: row for row in evidence['mechanism']['primary_contrasts']}
    forest = {}
    for name, key, y in [('Координация заявок', 'C_rho', 3), ('Оценка дилера', 'C_sigma', 2),
                         ('Взаимодействие', 'C_interaction', 1)]:
        forest[name + ' interval'] = {'xVal': contrasts[key]['ci95'], 'yVal': [y, y]}
        forest[name] = {'xVal': [contrasts[key]['estimate']], 'yVal': [y]}
    forest['Ноль'] = {'xVal': [0, 0], 'yVal': [.5, 3.5]}
    bars = []
    for title, row in zip(['Волатильность', 'Эксцесс', 'ACF |r|'], evidence['calibration']['baseline_model_vs_actual']):
        bars.append({title: {'cat': ['Данные', 'Модель'], 'val': [row['actual'], row['model_mean']]}})
    exposure = {}
    rows = evidence['exposure_effects']['rows']
    for row in rows:
        x, (low, high) = row['exposure'], row['ci95_simultaneous']
        label = f'{x:g}'
        exposure['95% интервал, e=' + label] = {'xVal': [x, x], 'yVal': [low, high]}
        exposure['e=' + label + ' low'] = {'xVal': [x - .018, x + .018], 'yVal': [low, low]}
        exposure['e=' + label + ' high'] = {'xVal': [x - .018, x + .018], 'yVal': [high, high]}
    exposure['Ноль'] = {'xVal': [.4, 1.6], 'yVal': [0, 0]}
    exposure['Средняя разница окон'] = {'xVal': [row['exposure'] for row in rows], 'yVal': [row['estimate'] for row in rows]}
    return {3: [memory], 10: [forest], 11: bars, 14: [exposure]}


def shape_texts(slide):
    result = {}
    for shape in slide.findall('.//p:sp', NS):
        prop = shape.find('p:nvSpPr/p:cNvPr', NS)
        if prop is None:
            continue
        text = '\n'.join(''.join(t.text or '' for t in paragraph.findall('.//a:t', NS))
                          for paragraph in shape.findall('p:txBody/a:p', NS))
        result[prop.get('name')] = text
    return result


def table_values(table):
    return [['\n'.join(''.join(t.text or '' for t in p.findall('.//a:t', NS))
                      for p in cell.findall('a:txBody/a:p', NS)) for cell in row.findall('a:tc', NS)]
            for row in table.findall('a:tr', NS)]


def fmt(value, decimals=3, signed=False):
    text = f'{value:+.{decimals}f}' if signed else f'{value:.{decimals}f}'
    return text.replace('.', ',').replace('-', '−')


def interval(values, decimals=3):
    return '[' + '; '.join(fmt(value, decimals) for value in values) + ']'


def check_labels_and_tables(slides, evidence, audit):
    tests = {row['id']: row for row in evidence['primary_tests']['rows']}
    h1, h2, h3 = tests['H1'], tests['H2'], tests['H3']
    labels = {
        (7, 'Window levels'): f"10 дней: {fmt(h1['short_mean'], 2)}%      120 дней: {fmt(h1['long_mean'], 2)}%",
        (7, 'H1 value'): fmt(h1['estimate'], signed=True) + ' п.п.',
        (7, 'H1 interval'): '95% интервал: ' + interval(h1['ci95_bootstrap_t']) + ' п.п.',
        (7, 'H2 estimate'): fmt(h2['relative_change_percent'], 2, True) + '%',
        (7, 'H2 units'): 'относительно длинного окна',
        (7, 'H3 estimate'): fmt(h3['estimate'], signed=True),
        (7, 'H3 units'): 'п.п. на единицу e\n95% ДИ ' + interval(h3['ci95_bootstrap_t']),
        (11, 'Gate count'): f"{evidence['calibration']['validation_gate_passed_count']} из {evidence['calibration']['candidate_count']}",
        (14, 'H3 slope'): fmt(h3['estimate'], signed=True),
        (14, 'H3 slope interval'): 'п.п. на +1 к e\n95% ' + interval(h3['ci95_bootstrap_t'])}
    c_rho = next(row for row in evidence['mechanism']['primary_contrasts'] if row['id'] == 'C_rho')
    labels[10, 'Estimate'] = fmt(c_rho['estimate'], signed=True)
    for (number, name), expected in labels.items():
        audit.equal(f'labels.slide{number}.{name}', shape_texts(slides[number]).get(name), expected)
    d = {row['id']: row for row in evidence['mechanism']['descriptive_window_effects']}
    cell = lambda key: key + '  ' + fmt(d[key]['estimate'], 4, True) + '\n' + interval(d[key]['ci95'], 4)
    expected15 = [['Источник σ / ρ', 'ρ: своя история', 'ρ: контрольная'],
                  ['σ: своя', cell('D11'), cell('D10')], ['σ: контрольная', cell('D01'), cell('D00')]]
    candidates = evidence['calibration']['candidate_effects']
    baseline = next(row for row in candidates if row['candidate_id'] == 50)
    expected16 = [['Оценка', 'Пар', 'Эффект, п.п.', 'Отдельный 95% ДИ', 'Назначение'],
                  ['H1 · v0.4', str(h1['n_independent_pairs']), fmt(h1['estimate'], 5, True), interval(h1['ci95_bootstrap_t'], 5), 'Основная репликация\nbootstrap-t'],
                  ['D11 · механизм', str(evidence['mechanism']['n_seed_blocks']), fmt(d['D11']['estimate'], 5, True), interval(d['D11']['ci95'], 5), 'Контрасты механизма\nописательный bootstrap-t'],
                  ['Кандидат 50', str(baseline['n_pairs']), fmt(baseline['volatility_difference']['estimate'], 5, True), interval(baseline['volatility_difference']['ci95'], 5), 'Аудит калибровок\nописательный t-интервал']]
    expected17 = [['ID', 'Эффект', 'Отдельный 95% ДИ', 'Train / valid.']]
    for row in candidates:
        expected17.append([str(row['candidate_id']) + ('*' if row['is_baseline'] else ''),
                           fmt(row['volatility_difference']['estimate'], 5, True), interval(row['volatility_difference']['ci95'], 4),
                           ('да' if row['train_gate_passed'] else 'нет') + ' / ' + ('да' if row['validation_gate_passed'] else 'нет')])
    for number, expected in [(15, expected15), (16, expected16), (17, expected17)]:
        tables = slides[number].findall('.//a:tbl', NS)
        audit.check(f'tables.slide{number}.one_native_table', len(tables) == 1)
        if len(tables) == 1:
            audit.equal(f'tables.slide{number}.exact_scientific_values', table_values(tables[0]), expected)
    return len(labels)


def audit_media(package, slides, audit):
    media = [entry for entry in package.infolist() if entry.filename.startswith('ppt/media/') and not entry.is_dir()]
    details = []
    try:
        from PIL import Image
    except ImportError:
        Image = None
    for entry in media:
        data = package.read(entry.filename)
        valid, error, format_name, dimensions = bool(data), None, None, None
        if not data:
            error = 'Empty media part'
        elif Image is not None:
            try:
                with Image.open(io.BytesIO(data)) as picture:
                    format_name, dimensions = picture.format, list(picture.size)
                    picture.verify()
            except Exception as failure:
                valid, error = False, str(failure)
        else:
            valid = data.startswith(b'\x89PNG\r\n\x1a\n')
            format_name = 'PNG signature only' if valid else None
            error = None if valid else 'Pillow unavailable and media is not verified PNG'
        audit.check('media.' + entry.filename, valid, bytes=len(data), image_format=format_name,
                    image_dimensions=dimensions, error=error)
        details.append({'part': entry.filename, 'bytes': len(data), 'format': format_name, 'dimensions': dimensions})
    size = xml(package, 'ppt/presentation.xml').find('p:sldSz', NS)
    width, height = int(size.get('cx')), int(size.get('cy'))
    full_slide_images, picture_count = [], 0
    for number, slide in slides.items():
        for picture in slide.findall('.//p:pic', NS):
            picture_count += 1
            extent = picture.find('p:spPr/a:xfrm/a:ext', NS)
            if extent is not None and int(extent.get('cx')) >= .95 * width and int(extent.get('cy')) >= .95 * height:
                full_slide_images.append(number)
        # Also reject a raster slide background, which could bypass p:pic.
        if slide.find('p:cSld/p:bg//a:blip', NS) is not None:
            full_slide_images.append(number)
    audit.check('structure.no_full_slide_raster', not full_slide_images,
                picture_count=picture_count, full_slide_picture_or_raster_background_slides=full_slide_images)
    return details


def audit_deck(root, deck):
    audit = Audit()
    evidence_path = root / 'presentation/evidence.json'
    evidence = json_read(evidence_path)
    archived = json_read(root / 'research/archive/v0.5/release_manifest.json')
    output = {'schema_version': 1, 'artifact': str(deck), 'absolute_numeric_tolerance': TOLERANCE,
              'scope': 'Read-only data/editability audit against full-precision evidence; no new model runs or inference.',
              'slide_chart_map': {}, 'chart_checks': [], 'counts': {}}
    try:
        audit.equal('scientific_report.unchanged_v05', sha256(root / 'deliverables/report.pdf'), archived['artifact_sha256']['deliverables/report.pdf'])
        for name, expected in archived['frozen_engine_sha256'].items():
            audit.equal('frozen_engine.' + name, sha256(root / name), expected)
        for key in ['extension_v04', 'mechanism_v05', 'calibration_v05']:
            source = evidence['sources'][key]
            audit.equal('evidence.source.' + key, sha256(root / source['path']), source['sha256'])
        with zipfile.ZipFile(deck) as package:
            names = package.namelist()
            slide_names = [name for name in names if re.fullmatch(r'ppt/slides/slide\d+\.xml', name)]
            note_names = [name for name in names if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml', name)]
            chart_names = [name for name in names if re.search(r'/chart\d+\.xml$', name)]
            workbook_names = [name for name in names if name.endswith('.xlsx')]
            slides = {int(re.search(r'slide(\d+)\.xml$', name)[1]): xml(package, name) for name in slide_names}
            counts = {'slides': len(slide_names), 'notes': len(note_names), 'charts': len(chart_names),
                      'tables': sum(len(slide.findall('.//a:tbl', NS)) for slide in slides.values()),
                      'embedded_workbooks': len(workbook_names)}
            output['counts'] = counts
            audit.equal('structure.required_counts', counts, {'slides': 19, 'notes': 19, 'charts': 6, 'tables': 5, 'embedded_workbooks': 6})
            audit.equal('structure.slide_indices', sorted(slides), list(range(1, 20)))
            attached_notes, referenced_charts, chart_by_slide = [], [], {}
            for number, slide in sorted(slides.items()):
                part = f'ppt/slides/slide{number}.xml'
                rels = relationships(package, part)
                notes = [resolve(part, relation['Target']) for relation in rels.values() if relation['Type'].endswith('/notesSlide')]
                audit.check(f'notes.slide{number}.one_attached_note', len(notes) == 1 and notes[0] in note_names)
                attached_notes.extend(notes)
                if len(notes) == 1 and notes[0] in note_names:
                    text = ' '.join(t.text or '' for t in xml(package, notes[0]).findall('.//a:t', NS))
                    audit.check(f'notes.slide{number}.nonempty', len(text.strip()) > 20)
                paths = []
                for node in slide.findall('.//c:chart', NS):
                    relation = rels[node.get(REL_ID)]
                    if relation.get('TargetMode') == 'External':
                        raise ValueError('External chart relationship')
                    paths.append(resolve(part, relation['Target']))
                if paths:
                    chart_by_slide[number] = paths
                    referenced_charts.extend(paths)
            audit.equal('structure.notes_are_all_attached_once', sorted(attached_notes), sorted(note_names))
            audit.equal('structure.charts_are_all_attached_once', sorted(referenced_charts), sorted(chart_names))
            audit.equal('structure.chart_locations', {str(k): len(v) for k, v in chart_by_slide.items()}, {'3': 1, '10': 1, '11': 3, '14': 1})
            output['slide_chart_map'] = chart_by_slide
            expected = expected_charts(evidence)
            attached_workbooks = []
            for number, expected_group in expected.items():
                paths = chart_by_slide.get(number, [])
                if len(paths) != len(expected_group):
                    raise ValueError('Native chart count differs on slide ' + str(number))
                # The calibration panels are recognized by their unique series
                # names; other slides have one explicit multi-series chart.
                expected_by_names = {frozenset(group): group for group in expected_group}
                seen_signatures = []
                for path in paths:
                    chart = xml(package, path)
                    plot = chart.find('c:chart/c:plotArea', NS)
                    chart_types = [node.tag.rsplit('}', 1)[-1] for node in plot
                                   if node.tag.rsplit('}', 1)[-1].endswith('Chart')]
                    audit.equal('chart.native_type.' + path, chart_types,
                                [{3: 'lineChart', 10: 'scatterChart', 11: 'barChart', 14: 'scatterChart'}[number]])
                    series = series_data(chart)
                    name_set = frozenset(item['name'] for item in series)
                    if name_set not in expected_by_names:
                        raise ValueError('Unexpected/missing native series in ' + path + ': ' + str(sorted(name_set)))
                    seen_signatures.append(sorted(name_set))
                    wanted = expected_by_names[name_set]
                    book_name = workbook_for_chart(package, path, chart)
                    attached_workbooks.append(book_name)
                    with zipfile.ZipFile(io.BytesIO(package.read(book_name))) as book:
                        bad_links = external_workbook_dependencies(book)
                        audit.check('workbook.no_external_dependencies.' + book_name, not bad_links, external_links=bad_links)
                        sheets = worksheet_cells(book)
                        vector_count = 0
                        for item in series:
                            key = f'chart.slide{number}.{item["name"]}'
                            audit.equal(key + '.fields', sorted(item['fields']), sorted(wanted[item['name']]))
                            for kind, field in item['fields'].items():
                                desired = wanted[item['name']][kind]
                                audit.vector(key + '.' + kind + '.cache_vs_evidence', field['values'], desired)
                                cells = range_values(sheets, field['formula'])
                                audit.vector(key + '.' + kind + '.workbook_vs_evidence', cells, desired)
                                audit.vector(key + '.' + kind + '.workbook_vs_cache', cells, field['values'])
                                vector_count += 1
                    output['chart_checks'].append({'slide': number, 'chart_part': path, 'workbook_part': book_name,
                                                   'series_count': len(series), 'vector_count': vector_count,
                                                   'all_series_names': [item['name'] for item in series]})
                audit.equal(f'chart.slide{number}.all_expected_panels_once', sorted(seen_signatures),
                            sorted(sorted(group) for group in expected_group))
            audit.equal('structure.workbooks_are_all_attached_once', sorted(attached_workbooks), sorted(workbook_names))
            output['exact_numeric_label_count'] = check_labels_and_tables(slides, evidence, audit)
            output['media'] = audit_media(package, slides, audit)
    except Exception as error:
        audit.check('audit.execution_completed', False, error=type(error).__name__ + ': ' + str(error))
    output['checks'] = audit.checks
    output['check_count'] = len(audit.checks)
    output['numeric_comparisons'] = audit.numeric_comparisons
    output['maximum_absolute_numeric_error'] = audit.max_absolute_error
    output['failed_checks'] = [row['name'] for row in audit.checks if not row['passed']]
    output['passed'] = not output['failed_checks'] and len(output['chart_checks']) == 6
    output['status'] = 'passed' if output['passed'] else 'failed'
    output['input_sha256'] = {'deliverables/slides.pptx': sha256(deck), 'presentation/evidence.json': sha256(evidence_path),
                              'research/archive/v0.5/release_manifest.json': sha256(root / 'research/archive/v0.5/release_manifest.json'),
                              'deliverables/report.pdf': sha256(root / 'deliverables/report.pdf'),
                              'scripts/audit_presentation_v06.py': sha256(__file__)}
    output['limitations'] = [
        'Checks native OOXML data, embedded workbook bindings, exact rounded scientific labels and selected numerical backup tables. It does not certify visual layout, accessibility or PowerPoint application rendering.',
        'Full-slide raster check detects near-full-page picture objects and raster slide backgrounds; ordinary small logo images remain permitted and are validated as nonempty image files.',
        'Charts intentionally use 12 significant digits for embedded Excel compatibility. Full scientific values remain in evidence.json; absolute chart tolerance is 1e-10 in the displayed units.',
        'Image verification uses Pillow when available, otherwise a PNG signature check. Application repair warnings and PDF visual QA are handled separately.',
        'This is an AI-assisted computational presentation audit, not an independent research sample or human review.']
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT)
    parser.add_argument('--pptx', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    root = args.project.resolve()
    deck = args.pptx.resolve() if args.pptx else root / 'deliverables/slides.pptx'
    result = audit_deck(root, deck)
    destination = args.out or root / 'results/verification/presentation-data-v06.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({key: result[key] for key in ['passed', 'check_count', 'counts', 'numeric_comparisons',
                                                 'maximum_absolute_numeric_error', 'failed_checks']}, ensure_ascii=False))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
