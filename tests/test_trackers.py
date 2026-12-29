import unittest

from gil_replay.trackers import (
    BattleCounterTracker,
    FieldDiceTracker,
    HandSampleTracker,
    dice_delta,
)


class TrackerTests(unittest.TestCase):
    def test_battle_counter_requires_repeated_candidate(self):
        tracker = BattleCounterTracker()
        self.assertFalse(tracker.push((1, 3)))
        self.assertFalse(tracker.push((2, 3)))
        self.assertTrue(tracker.push((2, 3)))
        self.assertFalse(BattleCounterTracker().push((2, 3)))

    def test_field_dice_sample_gap_and_throttle(self):
        tracker = FieldDiceTracker(max_gap_ms=750)
        faces = ("pyro", "omni")
        for at_ms in (0, 250, 500):
            self.assertFalse(tracker.push(at_ms, faces))
        self.assertFalse(tracker.push(1500, faces))
        for at_ms in (1750, 2000):
            self.assertFalse(tracker.push(at_ms, faces))
        self.assertTrue(tracker.push(2250, faces))
        self.assertFalse(tracker.push(2500, faces))
        tracker.last_emitted = faces
        self.assertFalse(tracker.changed(("omni", "pyro")))
        self.assertTrue(tracker.changed(("omni",)))
        self.assertEqual(dice_delta(faces, ("omni",)), {"added": {}, "removed": {"pyro": 1}})

    def test_hand_sample_window_and_geometry(self):
        tracker = HandSampleTracker()
        cards = [{"slot": 0}]
        geometry = {"edge_positions": [0.4, 0.5]}
        self.assertFalse(tracker.push(0, cards, geometry))
        self.assertTrue(tracker.push(250, cards, geometry))
        for at_ms in range(500, 2500, 250):
            self.assertTrue(tracker.push(at_ms, cards, geometry))
        self.assertEqual(len(tracker.observations), 4)
        self.assertFalse(tracker.push(2750, cards, {"edge_positions": [0.3, 0.5]}))
        self.assertFalse(tracker.push(7000, cards, geometry))
        self.assertEqual(tracker.count, 1)
