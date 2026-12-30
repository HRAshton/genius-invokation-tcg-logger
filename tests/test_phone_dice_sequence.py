import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay.live_table import observe_phone_dice, observe_phone_dice_sequence


class PhoneDiceSequenceTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).parent / "fixtures" / "phone-fischl.png"
        self.frame = np.asarray(Image.open(path).convert("RGB")).copy()

    def test_matching_frames_preserve_positions(self):
        self.assertEqual(observe_phone_dice_sequence([self.frame, self.frame]),
                         observe_phone_dice(self.frame))

    def test_unclassified_bright_slot_is_not_empty(self):
        frame = self.frame.copy()
        frame[155:165, 715:725] = 220
        result = observe_phone_dice(frame)
        self.assertFalse(result["verified"])
        self.assertIsNone(result["total"])
        self.assertEqual(result["slots"][4], "?")

    def test_disagreement_keeps_pool_unknown(self):
        frame = self.frame.copy()
        frame[80:90, 715:725] = self.frame[99:109, 715:725]
        result = observe_phone_dice_sequence([self.frame, frame])
        self.assertFalse(result["verified"])
        self.assertIsNone(result["total"])
        self.assertEqual(result["slots"][0], "?")

    def test_missing_frames_are_unknown(self):
        self.assertFalse(observe_phone_dice_sequence([])["verified"])
