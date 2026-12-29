import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay.live_table import observe_live_table, observe_active_slot
from gil_replay.live_screens import (preview_visible, preview_detail_visible,
                                     visible_opponent_hand_count)


FIXTURES = Path(__file__).parent / "fixtures"


class LiveTableTests(unittest.TestCase):
    def test_character_detail_panel_requires_all_frame_edges(self):
        from gil_replay.phone_widgets import character_detail_panel
        frame=np.asarray(Image.open(FIXTURES/'phone-character-detail.png').convert('RGB')).copy()
        self.assertTrue(character_detail_panel(frame))
        frame[100:260,170:290]=40  # Skill text and art may change.
        self.assertTrue(character_detail_panel(frame))
        frame[283:288,164:297]=0
        self.assertFalse(character_detail_panel(frame))
        shimmer=np.asarray(Image.open(FIXTURES/'phone-character-detail-shimmer.png').convert('RGB')).copy()
        self.assertTrue(character_detail_panel(shimmer))
        shimmer[55:275,159:164]=128
        self.assertFalse(character_detail_panel(shimmer))
        normal=np.asarray(Image.open(FIXTURES/'phone-fischl.png').convert('RGB'))
        self.assertFalse(character_detail_panel(normal))

    def test_active_slot_shimmer_uses_consistent_adjacent_rows(self):
        frame=np.asarray(Image.open(FIXTURES/'phone-active-fischl-border.png').convert('RGB'))
        self.assertIsNone(observe_active_slot(frame,(307,386,465),top_y=196)['slot'])
        self.assertEqual(observe_active_slot(frame,(307,386,465))['slot'],1)
        self.assertIsNone(observe_active_slot(np.zeros_like(frame),(307,386,465))['slot'])
        conflicting=frame.copy()
        conflicting[199:204,357:363,2]=255
        self.assertIsNone(observe_active_slot(conflicting,(307,386,465))['slot'])

    def test_rhodeia_opening(self):
        frame = np.asarray(Image.open(FIXTURES / "phone-rhodeia.png").convert("RGB"))
        result = observe_live_table(frame, [2201, 1401, 1304], [307, 386, 465])
        self.assertEqual(result["active_character_id"], 2201)
        self.assertTrue(result["dice"]["verified"])
        self.assertEqual(result["dice"]["faces"],
                         ["omni", "omni", "omni", "electro", "electro", "hydro", "dendro", "anemo"])

    def test_fischl_after_switch(self):
        frame = np.asarray(Image.open(FIXTURES / "phone-fischl.png").convert("RGB"))
        result = observe_live_table(frame, [2201, 1401, 1304], [307, 386, 465])
        self.assertEqual(result["active_character_id"], 1401)
        self.assertEqual(result["dice"]["faces"], ["omni", "electro", "electro", "anemo"])
        self.assertIn("field_objects", result["unresolved"])

    def test_preview_round_trip_screens(self):
        preview = np.asarray(Image.open(FIXTURES / "phone-preview.png").convert("RGB"))
        panel = np.asarray(Image.open(FIXTURES / "phone-preview-panel.png").convert("RGB"))
        self.assertTrue(preview_visible(preview, preview))
        self.assertFalse(preview_detail_visible(preview, preview))
        self.assertTrue(preview_detail_visible(panel, preview))
        self.assertFalse(preview_visible(panel, preview))
        self.assertEqual(visible_opponent_hand_count(preview), 6)


if __name__ == "__main__":
    unittest.main()
