#!/usr/bin/env python3
"""Read-only English v0.8 presentation audit against immutable v0.7 science.

Default: source content, scope, provenance and formula localization. --pptx:
all slide/master/layout/table/chart/note text, all native data and workbooks,
formula placement/ALT, and numerical labels against the archived v0.7 deck.
No simulation, estimation, rendering, or presentation modification occurs.
Original AI-assisted implementation, OpenAI tools.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
from pathlib import Path
import re
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_presentation_v07 as previous

oo = previous.oo
ROOT = Path(__file__).resolve().parents[1]
CONTENT = 'docs/presentation-content-v08-en.json'
BASE_CONTENT = 'docs/presentation-content-v07.json'
EVIDENCE = 'presentation/evidence-v07.json'
EVIDENCE_SHA = '1b34b94bde755c68227184e905ca73ad512bbafcddd14314971aa2296a8c9675'
CYRILLIC = re.compile(r'[\u0400-\u052f]')
MATH = {**previous.FORMULAS, 'delta_before': r'\Delta = 0.50', 'delta_after': r'\Delta = 0.60'}
LOCALIZED_MATH = {'delta_before', 'delta_after'}
SCIENTIFIC_LABELS = {
    2: ['Position', 'Inventory before', 'Inventory after', 'Hedge action'],
    7: ['Window levels', 'H1 value', 'H1 interval', 'H2 estimate', 'H2 units', 'H3 estimate', 'H3 units'],
    10: ['Channel result 0', 'Channel result 1'],
    12: ['Window effect 0', 'Window effect 1', 'Timing paired result', 'Timing interval'],
    14: ['H3 slope', 'H3 slope interval'],
    16: ['Interval ' + str(i) for i in range(5)],
    17: ['Timing interval ' + str(i) for i in range(3)],
    18: ['Horizon values ' + str(i) for i in range(3)],
}
TABLE_SHAPES = {15: [[3, 3]], 20: [[5, 2]], 21: [[11, 4]], 22: [[7, 2]]}


def load(path):
    return json.loads(Path(path).read_text())


def permitted_paths(content):
    return [s['path'] for s in content['sources'].values() if s.get('path')]


def cyrillic_remnants(text, paths=()):
    """Exempt exact immutable source paths, never surrounding Russian prose."""
    for path in sorted(paths, key=len, reverse=True):
        text = text.replace(path, '[source path]')
    return [text[max(0, m.start() - 28):m.end() + 42] for m in CYRILLIC.finditer(text)]


def english(audit, label, text, paths=()):
    remains = cyrillic_remnants(text, paths)
    audit.check(label, not remains, residual_snippets=remains[:6])


def numerical_tokens(text, decimal_comma=False):
    """Numbers in scientific labels, with contrast IDs excluded from values."""
    text = re.sub(r'\b(?:D[01]{2}|[SR][01]|T_(?:own|donor|interaction))\b', '', text)
    text = text.replace('−', '-').replace('\u00a0', ' ')
    if not decimal_comma:
        # Thousands separators are English punctuation, not decimal marks.
        text = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', text)
    pattern = r'(?<![A-Za-z_])[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?'
    return [float(s.replace(',', '.')) for s in re.findall(pattern, text)]


def english_decimal_label(audit, label, text):
    # Nonzero values with one/two decimal places and zero-leading decimals
    # cannot be mistaken for an English thousands separator.
    invalid = re.search(r'\b0,\d|\b\d+,\d{1,2}(?!\d)', text)
    audit.check(label, invalid is None, observed=text if invalid else None)


def translated(text, translations):
    if text in translations:
        return translations[text]
    if text.endswith(' interval'):
        return translated(text[:-9], translations) + ' interval'
    if re.fullmatch(r'95% интервал, e=(?:0\.5|0\.75|1|1\.25|1\.5)', text):
        return '95% CI, e=' + text.split('=', 1)[1]
    match = re.fullmatch(r'(1|5|21) дн\.', text)
    if match:
        return match[1] + (' day' if match[1] == '1' else ' days')
    if CYRILLIC.search(text):
        raise ValueError('Missing explicit English translation: ' + text[:160])
    return text


def validate_content(root, content, audit):
    old = load(root / BASE_CONTENT)
    audit.equal('content.language', content['language'], 'en')
    audit.equal('content.source_binding', content['source_content_sha256'], oo.sha256(root / BASE_CONTENT))
    audit.equal('content.no_new_simulations', content['new_market_simulations'], 0)
    audit.equal('content.no_new_tests', content['new_hypothesis_tests'], 0)
    audit.equal('content.main_slides', content['main_slide_count'], 13)
    audit.equal('content.reserve_slides', content['backup_slide_count'], 9)
    audit.equal('content.declared_duration', content['main_duration_seconds'], 600)
    slides = content['slides']
    audit.equal('content.slide_sequence', [s['number'] for s in slides], list(range(1, 23)))
    audit.equal('content.actual_duration', sum(s['duration_seconds'] for s in slides), 600)
    paths = permitted_paths(content)
    for key in ('title',):
        english(audit, 'content.' + key + '.English', content[key])
    for author in content['authors']:
        english(audit, 'content.author.English', author)
    for number, slide in enumerate(slides, 1):
        before = old['slides'][number - 1]
        audit.equal(f'content.slide{number}.kind', slide['kind'], before['kind'])
        audit.equal(f'content.slide{number}.duration', slide['duration_seconds'], before['duration_seconds'])
        audit.equal(f'content.slide{number}.source_ids', slide['source_ids'], before['source_ids'])
        english(audit, f'content.slide{number}.title.English', slide['title'])
        english(audit, f'content.slide{number}.notes.English', slide['speaker_notes'], paths)
        audit.check(f'content.slide{number}.notes_substantive', len(slide['speaker_notes']) >= 80)
    audit.equal('content.source_ids', sorted(content['sources']), sorted(old['sources']))
    for key, source in content['sources'].items():
        before = old['sources'][key]
        for field in ('path', 'external_url'):
            audit.equal('content.source.' + key + '.' + field, source.get(field), before.get(field))
        english(audit, 'content.source.' + key + '.English', json.dumps(source, ensure_ascii=False), paths)
    for original, replacement in content['translations'].items():
        audit.check('translation.nonempty.' + original[:60], bool(replacement.strip()))
        english(audit, 'translation.English.' + original[:60], replacement, paths)
    # Minimal independent concept guards; these do not replace editorial review.
    guards = {
        3: [r'(finite|window)', r'(not|do not).*long.?memory'],
        6: [r'(not|no).*?(untouched|unseen|holdout)'],
        7: [r'other dealers', r'2[ ,]?000', r'(opening|issuance)', r'roll', r'relative'],
        10: [r'(family.*five|five.*family)', r'(both signs|either sign|includes zero)', r'(not|no).*?(absence|no effect|zero effect)'],
        11: [r'individual', r'(not|rather than).*mean'],
        12: [r'execution', r'unchanged', r'(not|no).*?(time.step|convergence)'],
        14: [r'(not|no).*monotonic'],
        16: [r'800', r'200', r'(separate|not pooled)'],
        17: [r'(separate|secondary)', r'famil', r'\b(not|no)\b.*?\b(all|overall|combined)\b'],
        18: [r'500', r'(old|saved|existing|original)', r'(not|no).*?(independent|replication)'],
        20: [r'implementation', r'(not|no).*?(realis|validat)'],
        21: [r'(ten|10)', r'(not|no).*?(impossib|all possible|cannot exist)'],
    }
    for number, patterns in guards.items():
        note = previous.normalized(slides[number - 1]['speaker_notes'])
        for pattern in patterns:
            audit.check(f'content.slide{number}.scope.{pattern}', re.search(pattern, note, re.I) is not None)
    dims = {int(k): v for k, v in content['table_dimensions'].items()}
    audit.equal('content.native_table_dimensions', dims, TABLE_SHAPES)


def formula_assets(root, audit):
    before = root / 'presentation/math-v07'
    after = root / 'presentation/math-v08'
    manifest = load(after / 'sources.json')
    audit.equal('formulas.source_names', sorted(manifest), sorted(MATH))
    hashes = {}
    for name, latex in MATH.items():
        audit.equal('formulas.' + name + '.source', manifest[name]['latex'], latex)
        audit.check('formulas.' + name + '.svg_source', latex in html.unescape((after / (name + '.svg')).read_text()))
        for suffix in ('png', 'svg'):
            original, path = before / (name + '.' + suffix), after / (name + '.' + suffix)
            old_sha, new_sha = oo.sha256(original), oo.sha256(path)
            if name in LOCALIZED_MATH:
                audit.check('formulas.' + name + '.' + suffix + '.localized', new_sha != old_sha)
            else:
                audit.equal('formulas.' + name + '.' + suffix + '.unchanged', new_sha, old_sha)
            hashes[str(path.relative_to(root))] = new_sha
    return hashes


def ordered_slides(package):
    rels = oo.relationships(package, 'ppt/presentation.xml')
    paths = [oo.resolve('ppt/presentation.xml', rels[s.get(oo.REL_ID)]['Target'])
             for s in oo.xml(package, 'ppt/presentation.xml').findall('p:sldIdLst/p:sldId', oo.NS)]
    return paths, {i: oo.xml(package, p) for i, p in enumerate(paths, 1)}


def chart_parts(package, part, slide):
    rels = oo.relationships(package, part)
    paths = []
    for c in slide.findall('.//c:chart', oo.NS):
        r = rels[c.get(oo.REL_ID)]
        if r.get('TargetMode') == 'External':
            raise ValueError('External chart dependency')
        paths.append(oo.resolve(part, r['Target']))
    return paths


def compare_series(audit, label, actual, original, translations):
    audit.equal(label + '.series_count', len(actual), len(original))
    if len(actual) != len(original):
        return
    for index, (now, before) in enumerate(zip(actual, original)):
        key = label + '.series' + str(index)
        audit.equal(key + '.translated_name', now['name'], translated(before['name'], translations))
        audit.equal(key + '.field_names', sorted(now['fields']), sorted(before['fields']))
        for field, wanted in before['fields'].items():
            values = wanted['values']
            if values and isinstance(values[0], str):
                values = [translated(v, translations) for v in values]
            audit.equal(key + '.' + field + '.exact_values', now['fields'][field]['values'], values)
            audit.vector(key + '.' + field + '.unchanged_values', now['fields'][field]['values'], values)


def axis_specs(chart):
    """Independent display-scale fingerprint; ignore generated IDs and prose."""
    plot = chart.find('c:chart/c:plotArea', oo.NS)
    if plot is None:
        return []
    specifications = []
    numeric = ('scaling/min', 'scaling/max', 'scaling/logBase', 'majorUnit', 'minorUnit',
               'crossesAt', 'tickLblSkip', 'tickMarkSkip')
    categorical = ('scaling/orientation', 'axPos', 'delete', 'crosses', 'crossBetween',
                   'majorTickMark', 'minorTickMark', 'tickLblPos', 'baseTimeUnit',
                   'majorTimeUnit', 'minorTimeUnit')
    for axis in plot:
        if axis.tag.rsplit('}', 1)[-1] not in ('valAx', 'catAx', 'dateAx', 'serAx'):
            continue
        record = {'type': axis.tag.rsplit('}', 1)[-1]}
        for field in numeric + categorical:
            node = axis.find('/'.join('c:' + p for p in field.split('/')), oo.NS)
            if node is not None:
                value = node.get('val')
                record[field] = float(value) if field in numeric else value
        number_format = axis.find('c:numFmt', oo.NS)
        if number_format is not None:
            record['numFmt'] = dict(number_format.attrib)
        specifications.append(record)
    return specifications


def language_package(package, content, audit):
    paths = permitted_paths(content)
    checked = []
    for part in package.namelist():
        if not part.endswith('.xml') or not part.startswith(('ppt/slides/', 'ppt/slideMasters/', 'ppt/slideLayouts/',
                                                            'ppt/notesSlides/', 'ppt/notesMasters/', 'ppt/charts/')):
            continue
        tree = oo.xml(package, part)
        text = ' '.join(n.text or '' for n in tree.findall('.//a:t', oo.NS))
        text += ' ' + ' '.join(n.text or '' for n in tree.findall('.//c:strCache/c:pt/c:v', oo.NS))
        for tag in ('p:cNvPr', 'p:cSld'):
            for n in tree.findall('.//' + tag, oo.NS):
                text += ' ' + ' '.join(n.get(k, '') for k in ('name', 'descr', 'title'))
        english(audit, 'package.English.' + part, text, paths if part.startswith('ppt/notes') else ())
        checked.append(part)
    return checked


def audit_native(root, target, baseline, content, evidence, audit):
    old_audit = load(root / 'results/verification/presentation-data-v07.json')
    old_hashes = [v for k, v in old_audit['input_sha256'].items() if k.endswith('deliverables/slides.pptx')]
    audit.check('baseline.single_recorded_deck_hash', len(old_hashes) == 1)
    audit.equal('baseline.matches_audited_v07_deck', oo.sha256(baseline), old_hashes[0])
    audit.check('baseline.v07_audit_passed', old_audit['passed'])
    translations = content['translations']
    charts, books, notes, formula_count = [], [], [], 0
    math_hashes = {oo.sha256(root / 'presentation/math-v08' / (name + '.png')): name for name in MATH}
    with zipfile.ZipFile(baseline) as frozen, zipfile.ZipFile(target) as package:
        old_paths, old_slides = ordered_slides(frozen)
        paths, slides = ordered_slides(package)
        audit.equal('native.slide_count', len(paths), 22)
        audit.equal('baseline.slide_count', len(old_paths), 22)
        language_parts = language_package(package, content, audit)
        for number, part in enumerate(paths, 1):
            slide, old_slide = slides[number], old_slides[number]
            old_text, new_text = oo.shape_texts(old_slide), oo.shape_texts(slide)
            audit.equal(f'slide{number}.title', previous.normalized(new_text.get('Title', '')),
                        previous.normalized(content['slides'][number - 1]['title']))
            rels = oo.relationships(package, part)
            note_parts = [oo.resolve(part, r['Target']) for r in rels.values() if r['Type'].endswith('/notesSlide')]
            audit.equal(f'slide{number}.attached_notes', len(note_parts), 1)
            notes += note_parts
            if len(note_parts) == 1:
                note = previous.normalized(' '.join(t.text or '' for t in oo.xml(package, note_parts[0]).findall('.//a:t', oo.NS)))
                record = content['slides'][number - 1]
                audit.check(f'slide{number}.full_English_note', previous.normalized(record['speaker_notes']) in note)
                for source_id in record['source_ids']:
                    for field in ('path', 'external_url'):
                        if content['sources'][source_id].get(field):
                            audit.check(f'slide{number}.source.{source_id}.{field}', content['sources'][source_id][field] in note)
            for label in SCIENTIFIC_LABELS.get(number, []):
                now, before = new_text.get(label), old_text.get(label)
                audit.check(f'slide{number}.{label}.exists', now is not None and before is not None)
                if now is not None and before is not None:
                    english_decimal_label(audit, f'slide{number}.{label}.decimal_points', now)
                    audit.vector(f'slide{number}.{label}.preserved_numbers', numerical_tokens(now), numerical_tokens(before, True))
            actual_tables, old_tables = slide.findall('.//a:tbl', oo.NS), old_slide.findall('.//a:tbl', oo.NS)
            dimensions = [[len(oo.table_values(t)), len(oo.table_values(t)[0])] for t in actual_tables]
            audit.equal(f'slide{number}.native_tables', dimensions, TABLE_SHAPES.get(number, []))
            for table_index, (now, before) in enumerate(zip(actual_tables, old_tables)):
                for row_index, (a_row, b_row) in enumerate(zip(oo.table_values(now), oo.table_values(before))):
                    for col_index, (a, b) in enumerate(zip(a_row, b_row)):
                        label = f'slide{number}.table{table_index}.{row_index}.{col_index}'
                        english_decimal_label(audit, label + '.decimal_points', a)
                        audit.vector(label + '.preserved_numbers', numerical_tokens(a), numerical_tokens(b, True))
            found = []
            for picture in slide.findall('.//p:pic', oo.NS):
                blip = picture.find('.//a:blip', oo.NS)
                if blip is None:
                    continue
                rel = rels[blip.get('{' + oo.NS['r'] + '}embed')]
                digest = hashlib.sha256(package.read(oo.resolve(part, rel['Target']))).hexdigest()
                formula = math_hashes.get(digest)
                props = picture.find('p:nvPicPr/p:cNvPr', oo.NS)
                if formula is not None:
                    found.append(formula)
                    audit.equal(f'slide{number}.formula.{formula}.ALT', props.get('descr'), MATH[formula])
                elif props.get('name', '').startswith(('Formula ', 'Equation ')):
                    audit.check(f'slide{number}.unknown_formula_asset', False, name=props.get('name'))
            audit.equal(f'slide{number}.formula_locations', sorted(found), sorted(previous.FORMULA_LOCATIONS.get(number, [])))
            formula_count += len(found)
            old_chart_paths = chart_parts(frozen, old_paths[number - 1], old_slide)
            new_chart_paths = chart_parts(package, part, slide)
            audit.equal(f'slide{number}.native_chart_count', len(new_chart_paths), len(old_chart_paths))
            for panel, (new_path, old_path) in enumerate(zip(new_chart_paths, old_chart_paths)):
                chart, original = oo.xml(package, new_path), oo.xml(frozen, old_path)
                series, original_series = oo.series_data(chart), oo.series_data(original)
                compare_series(audit, f'slide{number}.chart{panel}', series, original_series, translations)
                audit.equal(f'slide{number}.chart{panel}.axis_scales_unchanged', axis_specs(chart), axis_specs(original))
                new_types = [n.tag for n in chart.find('c:chart/c:plotArea', oo.NS) if n.tag.endswith('Chart')]
                old_types = [n.tag for n in original.find('c:chart/c:plotArea', oo.NS) if n.tag.endswith('Chart')]
                audit.equal(f'slide{number}.chart{panel}.native_type', new_types, old_types)
                book_part = oo.workbook_for_chart(package, new_path, chart)
                with zipfile.ZipFile(io.BytesIO(package.read(book_part))) as book:
                    audit.equal('workbook.no_external_links.' + book_part, oo.external_workbook_dependencies(book), [])
                    sheets = oo.worksheet_cells(book)
                    for sheet, cells in sheets.items():
                        english(audit, 'workbook.English.' + book_part + '/' + sheet,
                                ' '.join(str(v) for v in cells.values() if isinstance(v, str)), permitted_paths(content))
                    for s in series:
                        for field, values in s['fields'].items():
                            audit.vector(f'slide{number}.chart{panel}.{s["name"]}.{field}.editable_cells',
                                         oo.range_values(sheets, values['formula']), values['values'])
                charts.append(new_path)
                books.append(book_part)
        names = package.namelist()
        audit.equal('native.charts', len(charts), 9)
        audit.equal('native.workbooks', len(books), 9)
        audit.equal('native.formulas', formula_count, 17)
        audit.equal('native.notes_all_once', sorted(notes), sorted(n for n in names if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml', n)))
        audit.equal('native.charts_all_once', sorted(charts), sorted(n for n in names if re.search(r'/chart\d+\.xml$', n)))
        audit.equal('native.workbooks_all_once', sorted(books), sorted(n for n in names if n.endswith('.xlsx')))
        # Essential meanings are checked in visible English text, not notes only.
        visible = lambda n: previous.normalized(' '.join(t.text or '' for t in slides[n].findall('.//a:t', oo.NS))).lower()
        for n, patterns in {7: [r'120', r'ordinary'], 10: [r'(family.*5|family.*five|5.*comparisons|five.*comparisons)'],
                            11: [r'(individual|separate).*?(histor|path|series)', r'not.*?mean'],
                            12: [r'(family.*3|family.*three|3.*comparisons|three.*comparisons)'],
                            19: [r'last.*?clos', r'(before|next).*?step']}.items():
            for pattern in patterns:
                audit.check(f'slide{n}.visible_scope.{pattern}', re.search(pattern, visible(n), re.I) is not None)
        media = oo.audit_media(package, slides, audit)
    return {'counts': {'slides': 22, 'notes': len(notes), 'charts': len(charts), 'embedded_workbooks': len(books), 'formulas': formula_count},
            'language_xml_parts_checked': language_parts, 'media': media}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT)
    parser.add_argument('--pptx', type=Path)
    parser.add_argument('--baseline-pptx', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    root = args.project.resolve()
    audit, result, hashes = oo.Audit(), {}, {}
    try:
        evidence, content = load(root / EVIDENCE), load(root / CONTENT)
        audit.equal('science.frozen_evidence_sha', oo.sha256(root / EVIDENCE), EVIDENCE_SHA)
        result['optional_skips'] = previous.check_evidence(root, evidence, load(root / BASE_CONTENT), audit)
        validate_content(root, content, audit)
        hashes.update(formula_assets(root, audit))
        if args.pptx:
            target = args.pptx.resolve()
            baseline = args.baseline_pptx.resolve() if args.baseline_pptx else root / 'deliverables/archive/v0.7/slides.pptx'
            result.update(audit_native(root, target, baseline, content, evidence, audit))
            hashes[str(target)], hashes[str(baseline)] = oo.sha256(target), oo.sha256(baseline)
        for relative in (CONTENT, BASE_CONTENT, EVIDENCE, 'presentation/math-v08/sources.json',
                         'scripts/audit_presentation_v08.py', 'scripts/audit_presentation_v07.py', 'scripts/audit_presentation_v06.py'):
            hashes[relative] = oo.sha256(root / relative)
    except Exception as error:
        audit.check('audit.execution_completed', False, error=type(error).__name__ + ': ' + str(error))
    failures = [r for r in audit.checks if not r['passed']]
    result.update(schema_version=1, passed=not failures, status='passed' if not failures else 'failed',
                  audit_mode='English_sources_and_native_pptx' if args.pptx else 'portable_English_source_evidence',
                  check_count=len(audit.checks), checks=audit.checks, failed_checks=failures,
                  numeric_comparisons=audit.numeric_comparisons, maximum_absolute_numeric_error=audit.max_absolute_error,
                  input_sha256=hashes,
                  limitations=['Computational preservation/language guards supplement editorial and visual review; they cannot prove every sentence is well translated.',
                               'Exact immutable Cyrillic source filenames are allowed in source metadata, not in visible slide prose.',
                               'Two illustration equations localize decimal commas to decimal points. All other equation assets and scientific results remain unchanged.',
                               'No new simulations, inference, or pooled confidence coverage are introduced by this presentation release.'])
    output = args.out or root / 'results/verification/presentation-data-v08.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({k: result[k] for k in ('passed', 'audit_mode', 'check_count', 'numeric_comparisons',
                                         'maximum_absolute_numeric_error', 'failed_checks')}, ensure_ascii=False))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
