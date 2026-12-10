#!/usr/bin/env python3
# Prepared with OpenAI tools, 2026-12-10; assistance disclosed in SOURCE_NOTES.md.
"""Read-only rubric-focused v0.9 audit against the audited English v0.8 deck.

Checks slide remapping, retained scientific caveats, original chart/worksheet
numbers and axes, formula locations, and the newly visible H2 absolute effect.
No market simulations or inference are run. AI-assisted implementation: OpenAI tools.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_presentation_v08 as before

oo = before.oo
ROOT = Path(__file__).resolve().parents[1]
CONTENT = 'docs/presentation-content-v09-en.json'
BASE_CONTENT = 'docs/presentation-content-v08-en.json'
ORDER = [1, 2, 3, 4, 5, 6, 7, 14, 20, 11, 10, 13, 8, 9, 12, 15, 16, 17, 18, 19, 21, 22]
DURATIONS = [20, 55, 45, 50, 45, 50, 65, 65, 40, 60, 55, 50] + [0] * 10
REVERSE = {old: new for new, old in enumerate(ORDER, 1)}
TABLES = {REVERSE[n]: shapes for n, shapes in before.TABLE_SHAPES.items()}


def load(path):
    return json.loads(Path(path).read_text())


def validate_order(content, audit):
    """Use the approved independent permutation, never the deck's own mapping."""
    audit.equal('content.source_order', content.get('source_slide_order'), ORDER)
    slides = content.get('slides', [])
    audit.equal('content.slide_count', len(slides), 22)
    audit.equal('content.source_membership', [s.get('old_source_number') for s in slides], ORDER)
    audit.equal('content.slide_numbers', [s.get('number') for s in slides], list(range(1, 23)))
    audit.equal('content.durations', [s.get('duration_seconds') for s in slides], DURATIONS)
    audit.equal('content.main_count', content.get('main_slide_count'), 12)
    audit.equal('content.backup_count', content.get('backup_slide_count'), 10)
    audit.equal('content.declared_seconds', content.get('main_duration_seconds'), 600)
    audit.equal('content.actual_seconds', sum(s.get('duration_seconds', 0) for s in slides), 600)


def validate_content(root, content, audit):
    old = load(root / BASE_CONTENT)
    before.validate_content(root, old, audit)
    validate_order(content, audit)
    audit.equal('content.source_path', content.get('source_content_path'), BASE_CONTENT)
    audit.equal('content.source_sha', content.get('source_content_sha256'), oo.sha256(root / BASE_CONTENT))
    audit.equal('content.language', content.get('language'), 'en')
    audit.equal('content.no_new_market_simulations', content.get('new_market_simulations'), 0)
    audit.equal('content.no_new_statistical_tests', content.get('new_hypothesis_tests'), 0)
    audit.equal('content.sources_preserved', content.get('sources'), old['sources'])
    audit.equal('content.table_dimensions', {int(k): v for k, v in content['table_dimensions'].items()}, TABLES)
    paths = before.permitted_paths(content)
    for number, old_number in enumerate(ORDER, 1):
        now, original = content['slides'][number - 1], old['slides'][old_number - 1]
        label = f'content.new{number}.old{old_number}'
        audit.equal(label + '.kind', now['kind'], 'main' if number <= 12 else 'backup')
        audit.equal(label + '.title_preserved', now['title'], original['title'])
        audit.equal(label + '.sources', now['source_ids'], original['source_ids'])
        audit.equal(label + '.technical_notes_preserved', now['technical_notes_preserved'], original['speaker_notes'])
        audit.check(label + '.old_notes_in_full_notes', original['speaker_notes'] in now['speaker_notes'])
        before.english(audit, label + '.English', now['title'] + ' ' + now['speaker_notes'], paths)
        if number <= 12:
            audit.check(label + '.spoken_text', len(now.get('spoken_text', '')) >= 60)
            audit.check(label + '.spoken_text_in_full_notes', now['spoken_text'] in now['speaker_notes'])
    # These are narrow regression guards, not claims to verify prose quality.
    notes = lambda n: before.previous.normalized(content['slides'][n - 1]['speaker_notes']).lower()
    guards = {5: [r'paired.*?t', r'(regression|hc3)', r'holm', r'(0\.05|five.percent)', r'independent.*?pair'],
              6: [r'(not|no).*?untouched', r'fundamental', r'trend', r'noise'],
              7: [r'relative', r'(opening|roll)', r'other dealers', r'2[ ,]?000'],
              8: [r'(five|5)', r'500', r'(not|no).*?monotonic', r'(separate|individual).*?interval'],
              9: [r'(not|no).*?realis'],
              10: [r'individual', r'(not|rather than).*?mean'],
              11: [r'control', r'hedg', r'(off|without|zero|removed|disabled)', r'(both signs|zero effect|uncertain)']}
    for n, patterns in guards.items():
        for pattern in patterns:
            audit.check(f'content.slide{n}.scope.{pattern}', re.search(pattern, notes(n), re.I) is not None)


def h2_labels(root):
    """Independently read unrounded H2 from the frozen original analysis."""
    original = load(root / 'results/extension-v04/analysis.json')['replication']['tests']['H2']
    estimate = 100 * original['effect_size']
    lower, upper = [100 * v for v in original['studentized_bootstrap']['confidence_interval']]
    return {'H3 title': 'H2  Absolute change',
            'H3 estimate': f'{estimate:+.3f}',
            'H3 units': f'pp of initial notional/day\n95% CI [{lower:.3f}, {upper:.3f}]'}


def check_h2_labels(root, text, audit, prefix='slide7.H2_absolute'):
    for name, wanted in h2_labels(root).items():
        actual = text.get(name)
        audit.equal(prefix + '.' + name, actual, wanted)
        if actual is not None:
            before.english_decimal_label(audit, prefix + '.' + name + '.decimal_points', actual)
            audit.vector(prefix + '.' + name + '.numbers', before.numerical_tokens(actual), before.numerical_tokens(wanted))


def approved_text_changes(root):
    return {
        5: {'Source': 'H1/H2: paired t tests. H3: HC3 regression. Holm correction, α = 0.05. Independent pairs, not days'},
        7: {'Subtitle': 'H1 and H2: 500 independent window pairs at e = 1', **h2_labels(root)},
        10: {'Subtitle': 'Compare each signal with a control history; keep the other signal unchanged'},
        14: {'Subtitle': 'Five option exposure levels, with 500 independent window pairs at each'},
    }


def workbook_numbers(sheets):
    return {sheet: {address: value for address, value in cells.items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)}
            for sheet, cells in sheets.items()}


def native_audit(root, target, baseline, content, audit):
    archive = load(root / 'research/archive/v0.8/release_manifest.json')
    wanted = archive['source_sha256']['deliverables/slides.pptx']
    audit.equal('baseline.matches_audited_v08', oo.sha256(baseline), wanted)
    audit.equal('baseline.release', archive['release'], '0.8.0')
    allowed = approved_text_changes(root)
    math_hashes = {oo.sha256(root / 'presentation/math-v08' / (n + '.png')): n for n in before.MATH}
    charts, books, notes = [], [], []
    formula_count, text_count = 0, 0
    with zipfile.ZipFile(baseline) as frozen, zipfile.ZipFile(target) as package:
        old_paths, original_slides = before.ordered_slides(frozen)
        paths, slides = before.ordered_slides(package)
        audit.equal('native.slide_count', len(paths), 22)
        audit.equal('baseline.slide_count', len(old_paths), 22)
        languages = before.language_package(package, content, audit)
        for new_number, old_number in enumerate(ORDER, 1):
            label = f'slide{new_number}.from{old_number}'
            part, old_part = paths[new_number - 1], old_paths[old_number - 1]
            slide, original = slides[new_number], original_slides[old_number]
            now, expected = oo.shape_texts(slide), oo.shape_texts(original)
            if 'Page number' in expected:
                expected['Page number'] = f'{new_number:02}'
            expected.update(allowed.get(old_number, {}))
            audit.equal(label + '.shape_names', sorted(now), sorted(expected))
            for name, value in expected.items():
                audit.equal(label + '.text.' + name, now.get(name), value)
                text_count += 1
            audit.equal(label + '.title_content', before.previous.normalized(now.get('Title', '')),
                        before.previous.normalized(content['slides'][new_number - 1]['title']))
            if old_number == 7:
                check_h2_labels(root, now, audit)
            # Tables and all original formula sources travel with their slide.
            tables, originals = slide.findall('.//a:tbl', oo.NS), original.findall('.//a:tbl', oo.NS)
            dimensions = [[len(oo.table_values(t)), len(oo.table_values(t)[0])] for t in tables]
            audit.equal(label + '.table_dimensions', dimensions, TABLES.get(new_number, []))
            for index, (table, old_table) in enumerate(zip(tables, originals)):
                audit.equal(label + f'.table{index}.all_cells', oo.table_values(table), oo.table_values(old_table))
            rels = oo.relationships(package, part)
            found = []
            for picture in slide.findall('.//p:pic', oo.NS):
                blip = picture.find('.//a:blip', oo.NS)
                if blip is None:
                    continue
                relation = rels[blip.get('{' + oo.NS['r'] + '}embed')]
                digest = hashlib.sha256(package.read(oo.resolve(part, relation['Target']))).hexdigest()
                formula = math_hashes.get(digest)
                props = picture.find('p:nvPicPr/p:cNvPr', oo.NS)
                if formula:
                    found.append(formula)
                    audit.equal(label + '.formula.' + formula + '.ALT', props.get('descr'), before.MATH[formula])
                elif props.get('name', '').startswith(('Formula ', 'Equation ')):
                    audit.check(label + '.unknown_formula', False, name=props.get('name'))
            audit.equal(label + '.formula_locations', sorted(found), sorted(before.previous.FORMULA_LOCATIONS.get(old_number, [])))
            formula_count += len(found)
            n_parts = [oo.resolve(part, r['Target']) for r in rels.values() if r['Type'].endswith('/notesSlide')]
            audit.equal(label + '.notes_attached', len(n_parts), 1)
            notes.extend(n_parts)
            if len(n_parts) == 1:
                text = before.previous.normalized(' '.join(t.text or '' for t in oo.xml(package, n_parts[0]).findall('.//a:t', oo.NS)))
                record = content['slides'][new_number - 1]
                for key in ('speaker_notes', 'technical_notes_preserved'):
                    audit.check(label + '.notes.' + key, before.previous.normalized(record[key]) in text)
                for source in record['source_ids']:
                    for field in ('path', 'external_url'):
                        if content['sources'][source].get(field):
                            audit.check(label + f'.source.{source}.{field}', content['sources'][source][field] in text)
            actual_charts = before.chart_parts(package, part, slide)
            old_charts = before.chart_parts(frozen, old_part, original)
            audit.equal(label + '.chart_count', len(actual_charts), len(old_charts))
            for index, (new_path, old_path) in enumerate(zip(actual_charts, old_charts)):
                chart, old_chart = oo.xml(package, new_path), oo.xml(frozen, old_path)
                series = oo.series_data(chart)
                before.compare_series(audit, label + f'.chart{index}', series, oo.series_data(old_chart), {})
                audit.equal(label + f'.chart{index}.axes', before.axis_specs(chart), before.axis_specs(old_chart))
                types = lambda x: [n.tag for n in x.find('c:chart/c:plotArea', oo.NS) if n.tag.endswith('Chart')]
                audit.equal(label + f'.chart{index}.chart_type', types(chart), types(old_chart))
                book_path, old_book_path = oo.workbook_for_chart(package, new_path, chart), oo.workbook_for_chart(frozen, old_path, old_chart)
                with zipfile.ZipFile(io.BytesIO(package.read(book_path))) as book, zipfile.ZipFile(io.BytesIO(frozen.read(old_book_path))) as old_book:
                    audit.equal(label + f'.chart{index}.external_dependencies', oo.external_workbook_dependencies(book), [])
                    cells, old_cells = oo.worksheet_cells(book), oo.worksheet_cells(old_book)
                    audit.equal(label + f'.chart{index}.all_workbook_numbers', workbook_numbers(cells), workbook_numbers(old_cells))
                    for sheet, values in cells.items():
                        before.english(audit, label + f'.chart{index}.English.' + sheet,
                                       ' '.join(v for v in values.values() if isinstance(v, str)), before.permitted_paths(content))
                    for s in series:
                        for field, values in s['fields'].items():
                            audit.vector(label + f'.chart{index}.{s["name"]}.{field}.editable_cells',
                                         oo.range_values(cells, values['formula']), values['values'])
                charts.append(new_path)
                books.append(book_path)
        names = package.namelist()
        for label, count, wanted_count in [('charts', len(charts), 9), ('workbooks', len(books), 9), ('formulas', formula_count, 17)]:
            audit.equal('native.' + label, count, wanted_count)
        audit.equal('native.notes_exactly_once', sorted(notes), sorted(n for n in names if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml', n)))
        audit.equal('native.charts_exactly_once', sorted(charts), sorted(n for n in names if re.search(r'/chart\d+\.xml$', n)))
        audit.equal('native.workbooks_exactly_once', sorted(books), sorted(n for n in names if n.endswith('.xlsx')))
        media = oo.audit_media(package, slides, audit)
    return {'counts': {'slides': 22, 'main': 12, 'backup': 10, 'charts': len(charts), 'embedded_workbooks': len(books), 'formulas': formula_count, 'checked_shape_texts': text_count},
            'language_xml_parts_checked': languages, 'media': media}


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
        evidence, content = load(root / before.EVIDENCE), load(root / CONTENT)
        audit.equal('science.frozen_evidence', oo.sha256(root / before.EVIDENCE), before.EVIDENCE_SHA)
        result['optional_skips'] = before.previous.check_evidence(root, evidence, load(root / before.BASE_CONTENT), audit)
        validate_content(root, content, audit)
        hashes.update(before.formula_assets(root, audit))
        if args.pptx:
            target = args.pptx.resolve()
            baseline = args.baseline_pptx.resolve() if args.baseline_pptx else root / 'deliverables/archive/v0.8/slides.pptx'
            result.update(native_audit(root, target, baseline, content, audit))
            hashes[str(target)], hashes[str(baseline)] = oo.sha256(target), oo.sha256(baseline)
        for p in (CONTENT, BASE_CONTENT, before.EVIDENCE, 'results/extension-v04/analysis.json', 'scripts/audit_presentation_v09.py'):
            hashes[p] = oo.sha256(root / p)
    except Exception as error:
        audit.check('audit.execution_completed', False, error=type(error).__name__ + ': ' + str(error))
    failures = [r for r in audit.checks if not r['passed']]
    result.update(schema_version=1, passed=not failures, status='passed' if not failures else 'failed',
                  audit_mode='v09_sources_and_native_pptx' if args.pptx else 'portable_v09_sources',
                  check_count=len(audit.checks), checks=audit.checks, failed_checks=failures,
                  numeric_comparisons=audit.numeric_comparisons, maximum_absolute_numeric_error=audit.max_absolute_error,
                  input_sha256=hashes,
                  limitations=['Computational checks supplement human understanding and visual review; they do not assign or guarantee an examination mark.',
                               'All original notes and scientific displays remain, except one duplicate H3 card replaced by the original H2 absolute effect and interval.',
                               'No new market simulations, calibration changes or statistical tests are introduced.'])
    output = args.out or root / 'results/verification/presentation-data-v09.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({k: result[k] for k in ('passed', 'audit_mode', 'check_count', 'numeric_comparisons', 'maximum_absolute_numeric_error', 'failed_checks')}, ensure_ascii=False))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    sys.exit(main())
