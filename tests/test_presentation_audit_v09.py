# Prepared with OpenAI tools, 2026-12-10; assistance disclosed in SOURCE_NOTES.md.
"""Tamper guards for the v0.9 reorder and absolute/relative turnover display."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import audit_presentation_v09 as presentation


def failures(audit):
    return [c['name'] for c in audit.checks if not c['passed']]


class SimplifiedPresentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.content = json.loads((ROOT / presentation.CONTENT).read_text())

    def test_remap_guard_rejects_lost_slide_and_relegated_sensitivity(self):
        correct = presentation.oo.Audit()
        presentation.validate_order(self.content, correct)
        self.assertEqual(failures(correct), [])
        for source in (20, 15):
            altered = copy.deepcopy(self.content)
            # Even consistent-looking self-reported mapping may omit H3 or move
            # it back to backup; the audit binds to an independent permutation.
            altered['source_slide_order'][7] = source
            altered['slides'][7]['old_source_number'] = source
            audit = presentation.oo.Audit()
            presentation.validate_order(altered, audit)
            self.assertIn('content.source_order', failures(audit))
            self.assertIn('content.source_membership', failures(audit))

    def test_h2_panel_rejects_relative_units_or_wrong_interval(self):
        original = presentation.h2_labels(ROOT)
        valid = presentation.oo.Audit()
        presentation.check_h2_labels(ROOT, original, valid)
        self.assertEqual(failures(valid), [])
        for key, value in [('H3 estimate', '+8.46'),
                           ('H3 units', '% relative to the long window\n95% CI [0.525, 0.545]'),
                           ('H3 units', 'pp of initial notional/day\n95% CI [0.289, 0.392]')]:
            altered = {**original, key: value}
            audit = presentation.oo.Audit()
            presentation.check_h2_labels(ROOT, altered, audit)
            self.assertIn('slide7.H2_absolute.' + key, failures(audit))

    def test_shorter_story_does_not_drop_original_scope_notes(self):
        valid = presentation.oo.Audit()
        presentation.validate_content(ROOT, self.content, valid)
        self.assertEqual(failures(valid), [])
        altered = copy.deepcopy(self.content)
        # Removing the original caveat from the actual delivered note must fail
        # even if a separate metadata field still claims it was preserved.
        altered['slides'][10]['speaker_notes'] = altered['slides'][10]['spoken_text']
        audit = presentation.oo.Audit()
        presentation.validate_content(ROOT, altered, audit)
        self.assertIn('content.new11.old10.old_notes_in_full_notes', failures(audit))


if __name__ == '__main__':
    unittest.main()
