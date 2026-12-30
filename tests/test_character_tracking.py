import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from gil_replay.boundaries import BoundaryEvent
from gil_replay.character_tracking import CharacterFact, CharacterStateTracker
from gil_replay.character_vision import observe_character_state, opponent_facts
from gil_replay.ledger import verify_bundle
from gil_replay.phone_enemy import observe
from gil_replay.recorder import MatchRecorder


class CharacterTrackingTests(unittest.TestCase):
    def test_distinct_frames_gap_and_unknown(self):
        tracker = CharacterStateTracker(750)
        fact = CharacterFact("player", 0, "hp", 8)
        self.assertEqual(tracker.push(0, (fact,)), ())
        self.assertEqual(tracker.push(0, (fact,)), ())
        self.assertEqual(tracker.push(250, (fact,)), (fact,))
        self.assertEqual(tracker.push(500, ()), ())
        self.assertEqual(tracker.push(750, (fact,)), ())
        self.assertEqual(tracker.push(1750, (fact,)), ())
        self.assertEqual(tracker.push(2000, (fact,)), (fact,))

    def test_conflicts_and_battle_reset(self):
        tracker = CharacterStateTracker(750)
        first = CharacterFact("opponent", 0, "active", 1)
        second = CharacterFact("opponent", 1, "active", 1)
        tracker.push(0, (first, second))
        self.assertEqual(tracker.push(250, (first,)), ())
        tracker.reset_side("opponent")
        self.assertEqual(tracker.push(500, (first,)), ())
        self.assertEqual(tracker.push(750, (first,)), (first,))

    def test_enemy_knockout_maps_stable_slots(self):
        observed = opponent_facts({
            "count": 1, "foe": [7], "living_slots": [1], "enemy_target": 0,
        })
        self.assertEqual(set(observed), {
            CharacterFact("opponent", 0, "hp", 0),
            CharacterFact("opponent", 1, "hp", 7),
            CharacterFact("opponent", 2, "hp", 0),
            CharacterFact("opponent", 1, "active", 1),
        })
        self.assertEqual(opponent_facts({"count": 2, "foe": [4, 4]}), ())
        self.assertEqual(opponent_facts({"count": 4, "foe": [4] * 4}), ())
        self.assertEqual(opponent_facts({"count": 3, "foe": [None] * 3}), ())

    def test_detector_adapter_requires_context_and_does_not_guess_hp(self):
        frame = np.zeros((360, 772, 3), dtype=np.uint8)
        self.assertEqual(observe_character_state(frame), ())
        prefix = "gil_replay.character_vision."
        with (
            patch(prefix + "widgets.turn_indicator", return_value=True),
            patch(prefix + "widgets.settled_action_frame", return_value=True),
            patch(prefix + "widgets.card_panel", return_value=False),
            patch(prefix + "widgets.character_detail_panel", return_value=False),
            patch(prefix + "widgets.forced_selection", return_value=None),
            patch(prefix + "widgets.defeated", return_value=False),
            patch(prefix + "widgets.hp", side_effect=[8, 7, 6]),
            patch(prefix + "observe_active_slot", return_value={"slot": 1, "verified": True}),
            patch(prefix + "observe_enemy", return_value={
                "count": 3, "foe": [4, None, 2], "enemy_target": 0,
            }),
        ):
            facts = set(observe_character_state(frame))
        self.assertEqual(facts, {
            CharacterFact("player", 0, "hp", 8),
            CharacterFact("player", 1, "hp", 7),
            CharacterFact("player", 2, "hp", 6),
            CharacterFact("player", 1, "active", 1),
            CharacterFact("opponent", 0, "hp", 4),
            CharacterFact("opponent", 2, "hp", 2),
            CharacterFact("opponent", 0, "active", 1),
        })

    def test_opponent_adapter_requires_stable_gate_and_validates_rows_independently(self):
        frame = np.zeros((360, 772, 3), dtype=np.uint8)
        prefix = "gil_replay.character_vision."
        with (
            patch(prefix + "widgets.turn_indicator", return_value=False),
            patch(prefix + "observe_turn_hint", return_value="opponent"),
            patch(prefix + "widgets.settled_action_frame", return_value=False),
            patch(prefix + "widgets.card_panel", return_value=False),
            patch(prefix + "widgets.character_detail_panel", return_value=False),
            patch(prefix + "widgets.forced_selection", return_value=None),
            patch(prefix + "widgets.defeated", return_value=False),
            patch(prefix + "widgets.hp", return_value=8) as hp,
            patch(prefix + "observe_active_slot", return_value={"slot": 1, "verified": True}),
            patch(prefix + "observe_enemy", return_value={
                "count": 3, "foe": [4, 6, 2], "enemy_target": 0,
            }) as enemy,
        ):
            self.assertEqual(observe_character_state(frame), ())
            facts = observe_character_state(frame, settled_opponent=True)
            self.assertEqual(sum(f.field == "hp" for f in facts), 6)
            self.assertEqual(sum(f.field == "active" for f in facts), 2)
            enemy.return_value = {"count": 3, "foe": [4, None, 2], "enemy_target": 0}
            own_only = observe_character_state(frame, settled_opponent=True)
            self.assertEqual(set(own_only), {
                *(CharacterFact("player", i, "hp", 8) for i in range(3)),
                CharacterFact("player", 1, "active", 1),
            })
            enemy.return_value = {"count": 3, "foe": [4, 6, 2], "enemy_target": 0}
            hp.return_value = None
            enemy_only = observe_character_state(frame, settled_opponent=True)
            self.assertEqual(set(enemy_only), {
                *(CharacterFact("opponent", i, "hp", v) for i, v in enumerate((4, 6, 2))),
                CharacterFact("opponent", 0, "active", 1),
            })
            with patch(prefix + "observe_active_slot", return_value={"slot": None, "verified": False}):
                self.assertEqual(observe_character_state(frame, settled_opponent=True), enemy_only)
            enemy.return_value = {"count": 3, "foe": [None, 6, 2], "enemy_target": 0}
            self.assertEqual(observe_character_state(frame, settled_opponent=True), ())
            enemy.return_value = {"count": 3, "foe": [4, 6, 2], "enemy_target": 0}
            with patch(prefix + "widgets.card_panel", return_value=True):
                self.assertEqual(observe_character_state(frame, settled_opponent=True), ())

    def test_side_dropout_breaks_only_that_sides_fact_confirmation(self):
        tracker = CharacterStateTracker(750)
        own = CharacterFact("player", 0, "hp", 8)
        enemy = CharacterFact("opponent", 1, "hp", 6)
        self.assertEqual(tracker.push(0, (own, enemy)), ())
        self.assertEqual(tracker.push(250, (own,)), (own,))
        self.assertEqual(tracker.push(500, (own, enemy)), (own,))
        self.assertEqual(set(tracker.push(750, (own, enemy))), {own, enemy})
        self.assertEqual(tracker.push(1000, (enemy,)), (enemy,))
        self.assertEqual(tracker.push(1250, (own, enemy)), (enemy,))
        self.assertEqual(tracker.push(1500, ()), ())
        self.assertEqual(tracker.push(1750, (own, enemy)), ())

    def test_recorded_enemy_fixtures(self):
        root = Path(__file__).parent / "fixtures"
        cases = (
            ("phone-enemy-three-right.png", [3, 8, 6], 2),
            ("phone-enemy-ko.png", [2, 7, 0], 0),
            ("phone-enemy-two-ko.png", [0, 7, 0], 1),
        )
        for name, hp, active in cases:
            with self.subTest(name=name):
                frame = np.asarray(Image.open(root / name).convert("RGB"))
                facts = set(opponent_facts(observe(frame)))
                self.assertEqual(facts, {
                    *(CharacterFact("opponent", i, "hp", value) for i, value in enumerate(hp)),
                    CharacterFact("opponent", active, "active", 1),
                })

    def test_replay_both_sides_and_no_duplicate_or_invented_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = MatchRecorder(
                output_directory=root, journal_path=root / "journal.jsonl",
                session_id="test", match_number=1, observer_id="us", opponent_id="them",
                source="synthetic", fps=4,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            initial = (
                CharacterFact("player", 0, "hp", 8),
                CharacterFact("player", 1, "hp", 7),
                CharacterFact("player", 1, "energy", 2),
                CharacterFact("player", 0, "active", 1),
                CharacterFact("opponent", 2, "hp", 4),
                CharacterFact("opponent", 2, "active", 1),
            )
            recorder.record_character_state(0, initial)
            recorder.record_character_state(250, initial)
            count = len(recorder.writer.events)
            recorder.record_character_state(500, initial)
            recorder.record_character_state(750, ())
            self.assertEqual(len(recorder.writer.events), count)
            players = recorder.writer.state["players"]
            self.assertEqual(players["us"]["characters"]["us.character_2"]["energy"], 2)
            self.assertEqual(players["them"]["characters"]["them.character_3"]["hp"], 4)
            self.assertIsNone(players["them"]["characters"]["them.character_1"]["hp"])

            for at_ms, hp, active in ((1000, 0, 1), (1500, 5, 0)):
                facts = (
                    CharacterFact("player", 0, "hp", hp),
                    CharacterFact("player", active, "active", 1),
                )
                recorder.record_character_state(at_ms, facts)
                recorder.record_character_state(at_ms + 250, facts)
                player = recorder.writer.state["players"]["us"]
                self.assertEqual(player["characters"]["us.character_1"]["defeated"], hp == 0)
                self.assertEqual(player["active_character"], f"us.character_{active + 1}")
            events = recorder.writer.events
            self.assertFalse(any(event["kind"] in {"damage", "healing"} for event in events))
            for event in events:
                if event["kind"] in {"character_state_observed", "active_character_changed"}:
                    self.assertTrue(event["evidence"])
            self.assertTrue(verify_bundle(recorder.writer.bundle())["valid"])
