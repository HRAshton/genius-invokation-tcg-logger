import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from gil_replay.boundaries import BoundaryEvent
from gil_replay.character_vision import observe_character_frame
from gil_replay.ledger import verify_bundle
from gil_replay.opponent_row import OpponentRow, OpponentRowTracker
from gil_replay.phone_enemy import observe
from gil_replay.recorder import MatchRecorder

ROOT = Path(__file__).parent / "fixtures"


class OpponentRowTests(unittest.TestCase):
    def test_recorded_layouts_and_knockout_are_distinct(self):
        for name, expected in (
            ("phone-enemy-two.png", OpponentRow((6, 6), 0)),
            ("phone-enemy-four.png", OpponentRow((4, 6, 4, 6), 0)),
            ("phone-enemy-ko.png", None),
            ("phone-enemy-two-ko.png", None),
        ):
            with self.subTest(name=name):
                rgb = np.asarray(Image.open(ROOT / name).convert("RGB"))
                self.assertEqual(OpponentRow.from_observation(observe(rgb)), expected)
        boss = ROOT.parents[1] / "src/gil_replay/assets/phone/oceanid-board-alt.png"
        rgb = np.asarray(Image.open(boss).convert("RGB"))
        self.assertEqual(OpponentRow.from_observation(observe(rgb)), OpponentRow((45,), 0))

    def test_unknown_and_temporal_confirmation(self):
        row = OpponentRow.from_observation({"count": 2, "foe": [None, 6], "enemy_target": 1})
        self.assertEqual(row, OpponentRow((None, 6), 1))
        for bad in (
            {"count": 2, "foe": [None, None], "enemy_target": None},
            {"count": 2, "foe": [6], "enemy_target": 0},
            {"count": 2, "foe": [0, 6], "enemy_target": 0},
            {"count": 1, "foe": [7], "enemy_target": 0, "living_slots": [1]},
        ):
            self.assertIsNone(OpponentRow.from_observation(bad))
        tracker = OpponentRowTracker(750)
        self.assertIsNone(tracker.push(0, row))
        self.assertIsNone(tracker.push(0, row))
        self.assertEqual(tracker.push(250, row), row)
        self.assertIsNone(tracker.push(500, None))
        self.assertIsNone(tracker.push(750, row))
        self.assertIsNone(tracker.push(1000, row))
        tracker.reset()
        self.assertIsNone(tracker.push(1250, row))
        self.assertEqual(tracker.push(1500, row), row)

    def test_character_frame_does_not_bind_unverified_row(self):
        rgb = np.zeros((360, 772, 3), dtype=np.uint8)
        prefix = "gil_replay.character_vision."
        with (
            patch(prefix + "widgets.turn_indicator", return_value=True),
            patch(prefix + "widgets.settled_action_frame", return_value=True),
            patch(prefix + "widgets.card_panel", return_value=False),
            patch(prefix + "widgets.character_detail_panel", return_value=False),
            patch(prefix + "widgets.forced_selection", return_value=None),
            patch(prefix + "observe_active_slot", return_value={"slot": None, "verified": False}),
            patch(prefix + "observe_enemy", return_value={
                "count": 4, "foe": [4, 6, 4, 6], "enemy_target": 0,
            }),
        ):
            facts, row = observe_character_frame(rgb)
        self.assertEqual(facts, ())
        self.assertEqual(row, OpponentRow((4, 6, 4, 6), 0))

    def test_replay_row_changes_do_not_invent_stable_ids_or_defeat(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = MatchRecorder(
                output_directory=root, journal_path=root / "journal.jsonl",
                session_id="test", match_number=1, observer_id="us", opponent_id="them",
                source="synthetic", fps=4,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            initial = recorder.writer.state["players"]["them"].copy()
            for at_ms, row in (
                (0, OpponentRow((4, 6, 4, 6), 0)),
                (500, None),
                (1000, OpponentRow((None, 6), 1)),
                (1500, OpponentRow((None, 6), 1)),
            ):
                recorder.record_opponent_row(at_ms, row)
                recorder.record_opponent_row(at_ms + 250, row)
            events = [e for e in recorder.writer.events if e["kind"] == "observation_unresolved"]
            self.assertEqual([e["payload"]["count"] for e in events], [4, 2])
            self.assertEqual(events[1]["payload"]["hp"], [None, 6])
            self.assertTrue(all(e["evidence"] for e in events))
            self.assertEqual(recorder.writer.state["players"]["them"], initial)
            self.assertTrue(verify_bundle(recorder.writer.bundle())["valid"])
