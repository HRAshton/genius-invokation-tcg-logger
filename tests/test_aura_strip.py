"""Synthetic calibration tests; these are not real-game acceptance."""
import unittest

import numpy as np

from gil_replay.aura_strip import AuraPosition, AuraStripCalibration, observe_aura_strip
from gil_replay.character_tracking import CharacterFact, CharacterStateTracker
from gil_replay.video_auras import _icons


class AuraStripTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.frame = rng.integers(0, 256, (360, 772, 3), dtype=np.uint8)
        self.positions = tuple(
            AuraPosition(x, 100, (self.frame[90:111, x-10:x+11].copy(),))
            for x in (100, 130)
        )
        self.calibration = AuraStripCalibration(self.positions, 2, complete=True)

    def icon(self, position, element):
        x, y = self.positions[position].x, self.positions[position].y
        self.frame[y-8:y+9, x-8:x+9] = _icons()[element]

    def observe(self):
        return observe_aura_strip(self.frame, "opponent", 1, self.calibration)

    def test_complete_sets_removal_and_reapplication_require_positive_empty(self):
        self.icon(0, "hydro")
        self.icon(1, "cryo")
        both = self.observe()
        self.assertEqual(both, CharacterFact("opponent", 1, "aura_set", ("cryo", "hydro")))
        tracker = CharacterStateTracker(750)
        self.assertEqual(tracker.push(0, (both,)), ())
        self.assertEqual(tracker.push(250, (both,)), (both,))
        self.frame[90:111, 120:141] = self.positions[1].empty_references[0]
        hydro = self.observe()
        self.assertEqual(hydro.value, ("hydro",))
        self.assertEqual(tracker.push(500, (hydro,)), ())
        self.assertEqual(tracker.push(750, (hydro,)), (hydro,))
        self.icon(1, "cryo")
        self.assertEqual(self.observe(), both)
        self.assertEqual(tracker.push(1000, (both,)), ())
        self.assertEqual(tracker.push(1250, (both,)), (both,))

    def test_empty_is_distinct_from_unreadable(self):
        self.assertEqual(self.observe().value, ())
        self.frame[90:111, 120:141] = 0
        self.assertIsNone(self.observe())

    def test_incomplete_or_invalid_calibration_abstains(self):
        for calibration in (
            AuraStripCalibration(self.positions, 2),
            AuraStripCalibration(self.positions, 3, True),
            AuraStripCalibration((), 0, True),
            AuraStripCalibration((self.positions[0], self.positions[0]), 2, True),
            AuraStripCalibration((AuraPosition(100, 100, ()),), 1, True),
            AuraStripCalibration((AuraPosition(100, 100, (np.zeros((21, 21, 3), np.uint8),)),),
                                 1, True),
        ):
            self.assertIsNone(observe_aura_strip(self.frame, "player", 0, calibration))
        self.assertIsNone(observe_aura_strip(self.frame[:100], "player", 0, self.calibration))
        self.assertIsNone(observe_aura_strip(self.frame, "player", 3, self.calibration))

    def test_duplicate_icons_and_conflicting_empty_reference_abstain(self):
        self.icon(0, "hydro")
        self.icon(1, "hydro")
        self.assertIsNone(self.observe())
        x = self.positions[0].x
        conflicting = AuraPosition(x, 100, (self.frame[90:111, x-10:x+11].copy(),))
        calibration = AuraStripCalibration((conflicting,), 1, True)
        self.assertIsNone(observe_aura_strip(self.frame, "player", 0, calibration))
