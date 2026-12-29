"""Generic pre-duel controls and repeated catalog identity on recorded frames."""
import unittest
from pathlib import Path

import cv2

from catalog_fixtures import require_snapshot_files

from gil_replay import encounter_ui, local_catalog, phone_screens

FIXTURES = Path(__file__).parent / 'fixtures/encounter'


def frame(name):
    return cv2.cvtColor(cv2.imread(str(FIXTURES / (name + '.png'))), cv2.COLOR_BGR2RGB)




class DuelControlsTests(unittest.TestCase):
    def test_challenge_ui_and_modal(self):
        pre = frame('duel-challenge-prebattle')
        panel = frame('duel-initial-roster')
        self.assertEqual(phone_screens.deck_phase(pre), 'prebattle')
        self.assertEqual(encounter_ui.classify(pre)['screen'], 'prebattle')
        self.assertEqual(encounter_ui.classify(panel)['screen'], 'opponent_preview')
        self.assertFalse(phone_screens.prebattle_controls(panel))
        self.assertFalse(phone_screens.initial_roster_preview(pre))

    def test_shifted_start_control(self):
        image = frame('duel-challenge-prebattle')
        original = image[308:342,587:691].copy()
        image[308:342,587:691] = 0
        image[309:343,589:693] = original
        self.assertTrue(phone_screens.prebattle_controls(image))

    def test_repeated_catalog_matches(self):
        require_snapshot_files(self, "character_faces.npz")
        image = frame('duel-initial-roster')
        refs = local_catalog.rgb_templates('characters')
        result = phone_screens.preview_portraits(image, refs, allow_catalog_duplicates=True)
        self.assertEqual([r['id'] for r in result], ['2101', '2202', '2101'])
        ambiguous = dict(refs, duplicate=refs['2101'])
        result = phone_screens.preview_portraits(image, ambiguous, allow_catalog_duplicates=True)
        self.assertEqual([r['id'] for r in result], [None, '2202', None])
