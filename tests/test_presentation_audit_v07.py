"""Scientific presentation guards; no rendering, simulation, or Office needed."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import audit_presentation_v07 as presentation


class PresentationEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evidence = json.loads((ROOT / 'presentation/evidence-v07.json').read_text())
        cls.content = json.loads((ROOT / 'docs/presentation-content-v07.json').read_text())

    def test_percentage_point_conversion_cannot_be_replaced_by_percent_change(self):
        row = dict(estimate=.002, standard_error=.0001, interval=[.001, .003],
                   estimate_percentage_points=.2, standard_error_percentage_points=.01,
                   interval_percentage_points=[.1, .3])
        valid = presentation.oo.Audit()
        presentation.scaled_estimate(valid, 'effect', row)
        self.assertTrue(all(c['passed'] for c in valid.checks))
        row['estimate_percentage_points'] = 1.0  # Relative to a 20% baseline.
        corrupted = presentation.oo.Audit()
        presentation.scaled_estimate(corrupted, 'effect', row)
        self.assertTrue(any(not c['passed'] for c in corrupted.checks))

    def test_adequacy_chart_uses_median_and_individual_range_not_ci_of_mean(self):
        data = copy.deepcopy(self.evidence)
        moment = data['adequacy']['model']['baseline500']['50']['train']['moments']['realized_volatility']
        moment.update(median=.2, mean=.21, individual_range=[.1, .3], mean_ci95_descriptive=[.205, .215])
        data['adequacy']['empirical']['train']['moments']['realized_volatility'] = .25
        plot = presentation.expected_charts(data)[11][0]
        self.assertEqual(plot['Медиана модели']['yVal'], [20.])
        self.assertEqual(plot['Историческая выборка']['yVal'], [25.])
        self.assertEqual(plot['Центральные 95% модельных историй']['yVal'], [10., 30.])
        self.assertNotEqual(plot['Центральные 95% модельных историй']['yVal'], [20.5, 21.5])

    def test_selected_primary_chart_keeps_original_family_five_intervals(self):
        data = copy.deepcopy(self.evidence)
        data['precision']['estimates']['R1'].update(estimate_percentage_points=.12,
                                                   interval_percentage_points=[-.03, .27])
        plot = presentation.expected_charts(data)[10][0]
        self.assertEqual(plot['Координация заявок interval']['xVal'], [-.03, .27])
        self.assertEqual(plot['Координация заявок']['xVal'], [.12])
        self.assertEqual(len(plot), 5)  # Two points, their intervals, zero reference.
        self.assertEqual(len(presentation.expected_charts(data)[16][0]), 11)

    def test_schedule_and_scope_guards_reject_missing_backup_note_and_extra_time(self):
        valid = presentation.oo.Audit()
        presentation.validate_content(self.content, valid)
        self.assertFalse([c for c in valid.checks if not c['passed']])
        changed = copy.deepcopy(self.content)
        changed['slides'][16]['speaker_notes'] = 'Общий 95-процентный охват всех исследований доказан.'
        changed['slides'][0]['duration_seconds'] += 10
        audit = presentation.oo.Audit()
        presentation.validate_content(changed, audit)
        failures = [c['name'] for c in audit.checks if not c['passed']]
        self.assertIn('content.actual_seconds', failures)
        self.assertTrue(any('slide17.scope' in name for name in failures))

    def test_formula_indices_and_timing_direction_are_fixed(self):
        self.assertEqual(presentation.FORMULAS['S1'], r'S_1=D_{11}-D_{01}')
        self.assertEqual(presentation.FORMULAS['R1'], r'R_1=D_{11}-D_{10}')
        self.assertEqual(presentation.FORMULAS['timing'], r'T=D_{\mathrm{start}}-D_{\mathrm{post}}')
        # In this deck t denotes the last completed close, not the next step;
        # the native label audit separately requires that explicit convention.
        self.assertIn(r'r_{t-w+1}', presentation.FORMULAS['rolling'])
        self.assertIn(r'r_t)', presentation.FORMULAS['rolling'])
        self.assertNotIn(r'r_{t+1}', presentation.FORMULAS['rolling'])


if __name__ == '__main__':
    unittest.main()
