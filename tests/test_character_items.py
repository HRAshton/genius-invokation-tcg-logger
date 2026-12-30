"""Synthetic character-item contracts; no claim of real layout calibration."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from gil_replay.character_item_vision import CountRegion, ItemZone, observe_character_items
from gil_replay.character_items import CharacterItemTracker, ItemObservation
from gil_replay.state import apply_event, initial_state


class CharacterItemTests(TestCase):
    def test_replay_replacement_removal_and_transfer_are_observations(self):
        tracker = CharacterItemTracker(750)
        state = initial_state("match", [{"id": "us", "characters": [{"id": "a"}, {"id": "b"}]}])
        first = ItemObservation("player", 0, "weapon", "weapon", True, card_id="100")
        second = replace(first, slot=1)
        frames = ((first,), (first,), (), (replace(first, present=False), second),
                  (replace(first, present=False), second))
        kinds = []
        for index, frame in enumerate(frames):
            for change in tracker.push(index * 250, frame):
                target = ("a", "b")[change.after.slot]
                payload = change.replay_payload("us", target)
                state = apply_event(state, {"kind": "character_status_set", "payload": payload})
                kinds.append(payload.get("removed", False))
        self.assertEqual(kinds.count(True), 1)
        self.assertEqual(state["players"]["us"]["characters"]["a"]["statuses"], {})
        self.assertEqual(state["players"]["us"]["characters"]["b"]["statuses"]
                         ["equipment:weapon"]["card_id"], "100")

    def test_unknown_target_and_occlusion_never_remove(self):
        tracker = CharacterItemTracker(750)
        weapon = ItemObservation("opponent", 2, "weapon", "weapon", True)
        self.assertFalse(tracker.push(0, (replace(weapon, slot=None),)))
        self.assertFalse(tracker.push(250, (weapon,)))
        change, = tracker.push(500, (weapon,))
        self.assertIsNone(change.after.card_id)
        self.assertEqual(change.replay_payload("them", "them.character_3")["id"], "equipment:weapon")
        self.assertFalse(tracker.push(750, ()))
        self.assertFalse(tracker.push(1000, (replace(weapon, present=False),)))
        removed, = tracker.push(1250, (replace(weapon, present=False),))
        self.assertTrue(removed.replay_payload("them", "them.character_3")["removed"])
        self.assertFalse(tracker.push(1500, (replace(weapon, present=False),)))

    def test_identity_refinement_replacement_and_independent_targets(self):
        tracker = CharacterItemTracker(750)
        a = ItemObservation("player", 1, "artifact", "artifact", True)
        b = ItemObservation("player", 0, "status", "shield", True, shield=2, uses=3)
        tracker.push(0, (a, b))
        self.assertEqual(len(tracker.push(250, (a, b))), 2)
        identified = replace(a, card_id="100", uses=2)
        tracker.push(500, (identified,))
        change, = tracker.push(750, (identified,))
        self.assertEqual(change.after.card_id, "100")
        replacement = replace(identified, card_id="101", uses=None)
        self.assertFalse(tracker.push(1000, (replacement,)))
        change, = tracker.push(1250, (replacement,))
        self.assertEqual(change.after.card_id, "101")
        self.assertIsNone(change.after.uses)
        reduced = replace(b, shield=1, uses=2)
        tracker.push(1500, (reduced,))
        change, = tracker.push(1750, (reduced,))
        self.assertEqual((change.after.shield, change.after.uses), (1, 2))
        self.assertEqual(change.replay_payload("us", "us.character_1")["id"], "status:shield")

    def test_conflict_gap_and_duplicate_timestamp_abstain(self):
        tracker = CharacterItemTracker(500)
        item = ItemObservation("player", 0, "status", "freeze", True)
        tracker.push(0, (item,))
        self.assertFalse(tracker.push(0, (item,)))
        self.assertFalse(tracker.push(250, (item, replace(item, present=False))))
        self.assertFalse(tracker.push(500, (item,)))
        self.assertFalse(tracker.push(1500, (item,)))
        self.assertEqual(len(tracker.push(1750, (item,))), 1)

    def test_calibrated_zone_presence_count_and_catalog_identity(self):
        rng = np.random.default_rng(42)
        frame = np.zeros((360, 772, 3), dtype=np.uint8)
        empty = rng.integers(0, 256, (12, 12, 3), dtype=np.uint8)
        occupied = rng.integers(0, 256, (12, 12, 3), dtype=np.uint8)
        count = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
        frame[10:22, 10:22] = occupied
        frame[30:38, 10:18] = count
        zone = ItemZone("opponent", 1, "weapon", "weapon", (10, 10, 12, 12),
                        empty, occupied, (40, 40, 40, 60), frozenset({"100"}),
                        uses=CountRegion((10, 30, 8, 8), {2: count}))
        unknown, = observe_character_items(frame, (zone,))
        self.assertTrue(unknown.present)
        self.assertIsNone(unknown.card_id)
        self.assertEqual(unknown.uses, 2)
        catalog = SimpleNamespace(cards={"100": SimpleNamespace(card_type="equipment")})
        with patch("gil_replay.character_item_vision.match_face", return_value={"id": "100"}):
            identified, = observe_character_items(frame, (zone,), catalog=catalog,
                                                  artwork_catalog={"100": {"id": "100"}},
                                                  faces={"art": occupied})
        self.assertEqual(identified.card_id, "100")
        frame[10:22, 10:22] = empty
        absent, = observe_character_items(frame, (zone,))
        self.assertFalse(absent.present)
        frame[10:22, 10:22] = 0
        unknown, = observe_character_items(frame, (zone,))
        self.assertIsNone(unknown.present)
