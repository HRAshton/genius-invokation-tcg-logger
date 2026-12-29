"""Recorded preview frames with starting-talent glow must retain own evidence."""
import unittest
from pathlib import Path

import cv2
import numpy as np

from gil_replay.local_catalog import rgb_templates
from gil_replay.preview_roster import read_three_preview, _three_bottom_rims

FIXTURES = Path(__file__).parent / 'fixtures'


def rgb(name):
    return cv2.cvtColor(cv2.imread(str(FIXTURES / name)), cv2.COLOR_BGR2RGB)


from catalog_fixtures import require_snapshot_files


class OpeningPreviewGlowTests(unittest.TestCase):
    def test_layout_geometry_without_catalog(self):
        original = rgb('opening-glow-preview-a.png')
        self.assertTrue(_three_bottom_rims(original))
        original[35:150, 270:344] = original[35:150, 185:259]
        self.assertFalse(_three_bottom_rims(original))
        self.assertFalse(_three_bottom_rims(rgb('phone-preview-timaeus.png')))

    def test_both_recorded_frames(self):
        require_snapshot_files(self, "character_faces.npz")
        for name in ('opening-glow-preview-a.png', 'opening-glow-preview-b.png'):
            with self.subTest(name=name):
                frame = rgb(name)
                self.assertTrue(_three_bottom_rims(frame))
                result = read_three_preview(frame, rgb('phone-preview.png'), rgb_templates('characters'))
                self.assertEqual(result['layout'], 'three_partial')
                self.assertTrue(result['own_verified'])
                self.assertFalse(result['opponent_verified'])
                self.assertEqual([r['id'] for r in result['ours']], [1101, 1305, 2301])
                self.assertEqual([r['id'] for r in result['opponent']], [None] * 3)

    def test_missing_enemy_slot_does_not_establish_three_layout(self):
        require_snapshot_files(self, "character_faces.npz")
        frame = rgb('opening-glow-preview-a.png')
        frame[35:150, 270:344] = frame[35:150, 185:259]
        self.assertFalse(_three_bottom_rims(frame))
        result = read_three_preview(frame, rgb('phone-preview.png'), rgb_templates('characters'))
        self.assertFalse(result.get('own_verified'))

    def test_unknown_own_card_still_blocks(self):
        require_snapshot_files(self, "character_faces.npz")
        frame = rgb('opening-glow-preview-a.png')
        frame[214:322, 277:337] = 0
        result = read_three_preview(frame, rgb('phone-preview.png'), rgb_templates('characters'))
        self.assertFalse(result.get('own_verified'))

    def test_four_card_layout_not_mistaken_for_three(self):
        require_snapshot_files(self, "character_faces.npz")
        frame = rgb('phone-preview-timaeus.png')
        self.assertFalse(_three_bottom_rims(frame))
        result = read_three_preview(frame, rgb('phone-preview.png'), rgb_templates('characters'))
        self.assertFalse(result.get('own_verified'))

    def test_single_centered_card_preserves_own_roster_without_identity(self):
        require_snapshot_files(self, "character_faces.npz")
        frame=rgb('opening-glow-preview-a.png')
        # Preserve the centered card and remove both neighboring cards.
        frame[35:150,270:344]=frame[35:150,185:259]
        frame[35:150,427:501]=frame[35:150,185:259]
        result=read_three_preview(frame,rgb('phone-preview.png'),rgb_templates('characters'),allow_single=True)
        self.assertTrue(result['own_verified'])
        self.assertEqual(result['layout'],'own_only')
        self.assertEqual([r['id'] for r in result['ours']],[1101,1305,2301])
        self.assertEqual([r['id'] for r in result['opponent']],[None])

    def test_two_card_preview_preserves_own_roster_without_enemy_identity(self):
        require_snapshot_files(self, "character_faces.npz")
        frame=rgb('opening-glow-preview-a.png')
        source=frame.copy()
        frame[35:153,270:502]=source[35:153,185:186]
        for old,new in ((277,316),(355,397)):
            frame[35:153,new:new+60]=source[35:153,old:old+60]
        result=read_three_preview(frame,rgb('phone-preview.png'),rgb_templates('characters'),allow_two=True)
        self.assertTrue(result['own_verified'])
        self.assertEqual(result['layout'],'own_only')
        self.assertEqual([r['id'] for r in result['opponent']],[None,None])
        frame[35:153,397:457]=source[35:153,185:186]
        from gil_replay.preview_roster import _two_bottom_rims
        self.assertFalse(_two_bottom_rims(frame))

    def test_recorded_two_card_preview_needs_no_prior_scout(self):
        require_snapshot_files(self, "character_faces.npz")
        frame=rgb('phone-preview-two-unknown.png')
        result=read_three_preview(frame,rgb('phone-preview.png'),rgb_templates('characters'))
        self.assertTrue(result['own_verified'])
        self.assertEqual(result['layout'],'own_only')
        self.assertEqual([r['id'] for r in result['ours']],[1101,1305,2301])
        self.assertEqual([r['id'] for r in result['opponent']],[None,None])
        frame[214:322,277:337]=0
        self.assertFalse(read_three_preview(frame,rgb('phone-preview.png'),
                                            rgb_templates('characters')).get('own_verified'))
