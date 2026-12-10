"""English presentation regression guards; no rendering, Office or markets."""
import copy
import io
import json
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import audit_presentation_v08 as presentation


def failures(audit):
    return [c['name'] for c in audit.checks if not c['passed']]


class EnglishPresentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.content = json.loads((ROOT / presentation.CONTENT).read_text())

    def test_only_exact_source_paths_are_exempt_from_english_guard(self):
        path = 'sources/Критерии.pdf'
        self.assertEqual(presentation.cyrillic_remnants('Source: ' + path, [path]), [])
        self.assertTrue(presentation.cyrillic_remnants('Источник: ' + path, [path]))
        self.assertTrue(presentation.cyrillic_remnants('sources/Критерии-другие.pdf', [path]))

    def test_numeric_localization_preserves_values_and_rejects_decimal_commas(self):
        original = 'S1 = −0,025; 2 000 дней; [−0,0226; +0,0726] п.п.'
        english = 'S1 = −0.025; 2 000 days; [−0.0226, +0.0726] pp'
        self.assertEqual(presentation.numerical_tokens(original, True), presentation.numerical_tokens(english))
        self.assertEqual(presentation.numerical_tokens('2,000 days; 50,000 draws'), [2000., 50000.])
        valid = presentation.oo.Audit()
        presentation.english_decimal_label(valid, 'localized', '2,000 days; [−0.0226, +0.0726] pp')
        self.assertEqual(failures(valid), [])
        for value in ('0,025 pp', '8,46%', '−2,5 pp'):
            invalid = presentation.oo.Audit()
            presentation.english_decimal_label(invalid, 'decimal', value)
            self.assertEqual(failures(invalid), ['decimal'])

    def test_series_checks_exact_values_as_well_as_translated_labels(self):
        before = [{'name': 'Интервал', 'fields': {'xVal': {'values': [-.02, .07]}}}]
        after = copy.deepcopy(before)
        after[0]['name'] = 'Interval'
        valid = presentation.oo.Audit()
        presentation.compare_series(valid, 'chart', after, before, {'Интервал': 'Interval'})
        self.assertEqual(failures(valid), [])
        # A tiny mutation is below the general display tolerance but still not
        # allowed when this release promises unchanged native scientific data.
        after[0]['fields']['xVal']['values'][0] += 1e-12
        corrupted = presentation.oo.Audit()
        presentation.compare_series(corrupted, 'chart', after, before, {'Интервал': 'Interval'})
        self.assertIn('chart.series0.xVal.exact_values', failures(corrupted))
        after[0]['name'] = 'Mean'
        corrupted = presentation.oo.Audit()
        presentation.compare_series(corrupted, 'chart', after, before, {'Интервал': 'Interval'})
        self.assertIn('chart.series0.translated_name', failures(corrupted))

    def test_dynamic_chart_labels_have_finite_explicit_translation_rules(self):
        self.assertEqual(presentation.translated('Координация interval', {'Координация': 'Coordination'}),
                         'Coordination interval')
        self.assertEqual(presentation.translated('95% интервал, e=0.75', {}), '95% CI, e=0.75')
        self.assertEqual(presentation.translated('1 дн.', {}), '1 day')
        self.assertEqual(presentation.translated('21 дн.', {}), '21 days')
        with self.assertRaises(ValueError):
            presentation.translated('Новая непроверенная категория', {})

    def test_axis_fingerprint_detects_clipping_log_scale_and_number_format_changes(self):
        ns = presentation.oo.NS['c']
        original = ET.fromstring(f'''<c:chartSpace xmlns:c="{ns}"><c:chart><c:plotArea>
          <c:valAx><c:axId val="11"/><c:scaling><c:orientation val="minMax"/>
          <c:min val="-0.1"/><c:max val="0.3"/></c:scaling><c:axPos val="b"/>
          <c:numFmt formatCode="0.00"/><c:majorUnit val="0.1"/></c:valAx>
          </c:plotArea></c:chart></c:chartSpace>''')
        same = copy.deepcopy(original)
        same.find('.//c:axId', presentation.oo.NS).set('val', '93')
        self.assertEqual(presentation.axis_specs(same), presentation.axis_specs(original))
        for field, attr, value in (('c:max', 'val', '.2'), ('c:orientation', 'val', 'maxMin'),
                                   ('c:numFmt', 'formatCode', '0%'), ('c:majorUnit', 'val', '.2')):
            changed = copy.deepcopy(original)
            changed.find('.//' + field, presentation.oo.NS).set(attr, value)
            self.assertNotEqual(presentation.axis_specs(changed), presentation.axis_specs(original))
        logarithmic = copy.deepcopy(original)
        ET.SubElement(logarithmic.find('.//c:scaling', presentation.oo.NS), '{' + ns + '}logBase', {'val': '10'})
        self.assertNotEqual(presentation.axis_specs(logarithmic), presentation.axis_specs(original))

    def test_scope_and_schedule_guards_reject_pooled_claim_and_new_experiments(self):
        valid = presentation.oo.Audit()
        presentation.validate_content(ROOT, self.content, valid)
        self.assertEqual(failures(valid), [])
        changed = copy.deepcopy(self.content)
        changed['new_market_simulations'] = 1
        changed['slides'][0]['duration_seconds'] += 10
        changed['slides'][16]['speaker_notes'] = (
            'The secondary family supports simultaneous 95% coverage across all research families. '
            'The three timing contrasts are evaluated on 400 paired blocks.')
        audit = presentation.oo.Audit()
        presentation.validate_content(ROOT, changed, audit)
        self.assertIn('content.no_new_simulations', failures(audit))
        self.assertIn('content.actual_duration', failures(audit))
        self.assertTrue(any('slide17.scope' in name for name in failures(audit)))

    def test_formula_localization_is_limited_to_two_illustrative_decimals(self):
        changed = {key for key, value in presentation.MATH.items()
                   if value != presentation.previous.FORMULAS[key]}
        self.assertEqual(changed, {'delta_before', 'delta_after'})
        self.assertEqual(presentation.MATH['delta_before'], r'\Delta = 0.50')
        self.assertEqual(presentation.MATH['delta_after'], r'\Delta = 0.60')
        self.assertIn(r'r_{t-w+1}', presentation.MATH['rolling'])
        self.assertNotIn(r'r_{t+1}', presentation.MATH['rolling'])

    def test_language_scan_includes_masters_layouts_tables_charts_and_notes(self):
        a, c, p = (presentation.oo.NS[k] for k in ('a', 'c', 'p'))
        payload = f'<p:sld xmlns:p="{p}" xmlns:a="{a}" xmlns:c="{c}"><a:t>Русский текст</a:t></p:sld>'
        parts = ['ppt/slides/slide1.xml', 'ppt/slideMasters/slideMaster1.xml',
                 'ppt/slideLayouts/slideLayout1.xml', 'ppt/notesSlides/notesSlide1.xml',
                 'ppt/notesMasters/notesMaster1.xml', 'ppt/charts/chart1.xml']
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as package:
            for name in parts:
                package.writestr(name, payload)
        buffer.seek(0)
        with zipfile.ZipFile(buffer) as package:
            audit = presentation.oo.Audit()
            scanned = presentation.language_package(package, self.content, audit)
        self.assertEqual(scanned, parts)
        self.assertEqual(len(failures(audit)), len(parts))


if __name__ == '__main__':
    unittest.main()
