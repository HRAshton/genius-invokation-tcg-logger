import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from gil_replay.boundaries import BoundaryEvent
from gil_replay.character_tracking import CharacterFact
from gil_replay.character_vision import observe_character_frame
from gil_replay.ledger import verify_bundle
from gil_replay.opponent_row import OpponentRow, PortraitTrackBinder
from gil_replay.recorder import MatchRecorder


def sample(*colors):
    return OpponentRow(tuple(6 for _ in colors), 0,
                       tuple(None if v is None else bytes([v])*576 for v in colors))


class PortraitTrackTests(unittest.TestCase):
    def test_single_unbound_row_does_not_permanently_disable_fixed_slots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = MatchRecorder(
                output_directory=root, journal_path=root / "journal.jsonl",
                session_id="test", match_number=1, observer_id="us", opponent_id="them",
                source="synthetic", fps=4,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            recorder.record_opponent_row(0, sample(20, 80))
            self.assertFalse(recorder.variable_opponent_layout)
            recorder.record_opponent_row(250, None)
            facts = (CharacterFact("opponent", 0, "hp", 7),)
            recorder.record_character_state(250, facts)
            recorder.record_character_state(500, facts)
            self.assertEqual(
                recorder.writer.state["players"]["them"]["characters"]["them.character_1"]["hp"], 7
            )
            self.assertTrue(verify_bundle(recorder.writer.bundle())["valid"])

    def test_unique_appearance_survives_layout_change_and_reorder(self):
        binder = PortraitTrackBinder(750)
        self.assertEqual(binder.push(0, sample(20, 80, 140, 200)), (None,)*4)
        ids = binder.push(250, sample(20, 80, 140, 200))
        self.assertEqual(len(set(ids)), 4)
        self.assertNotIn(None, ids)
        self.assertEqual(binder.push(500, sample(201, 21, 141)), (ids[3], ids[0], ids[2]))
        self.assertEqual(binder.push(750, sample(21, 201)), (ids[0], ids[3]))
        self.assertEqual(binder.push(1000, sample(21)), (ids[0],))

    def test_duplicates_missing_and_gaps_do_not_reuse_ids(self):
        binder = PortraitTrackBinder(750)
        binder.push(0, sample(20, 80, 80, 200))
        ids = binder.push(250, sample(20, 80, 80, 200))
        self.assertIsNotNone(ids[0])
        self.assertEqual(ids[1:3], (None, None))
        self.assertEqual(binder.push(500, sample(20, 80)), (ids[0], None))
        self.assertEqual(binder.push(750, sample(20, None)), ())
        self.assertEqual(binder.push(1000, sample(20)), (None,))
        new = binder.push(1250, sample(20))
        self.assertNotEqual(new[0], ids[0])
        self.assertEqual(binder.push(2500, sample(20)), (None,))
        self.assertNotEqual(binder.push(2750, sample(20))[0], new[0])
        binder.reset()
        self.assertEqual(binder.push(3000, sample(20)), (None,))

    def test_variable_three_card_row_does_not_use_fixed_slots(self):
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
                "count": 3, "foe": [4, 6, 2], "enemy_target": 0,
            }),
        ):
            facts, row = observe_character_frame(rgb, variable_opponent_layout=True)
            self.assertEqual(facts, ())
            self.assertEqual(row, OpponentRow((4, 6, 2), 0))
            self.assertEqual(row.portraits, (None, None, None))

    def test_row_evidence_retains_tracks_without_creating_roster_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = MatchRecorder(
                output_directory=root, journal_path=root / "journal.jsonl",
                session_id="test", match_number=1, observer_id="us", opponent_id="them",
                source="synthetic", fps=4,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            initial = recorder.writer.state["players"]["them"]
            for at_ms, row in ((0, sample(20, 80, 140, 200)), (500, sample(200, 20, 140))):
                recorder.record_opponent_row(at_ms, row)
                recorder.record_opponent_row(at_ms + 250, row)
            events = [e for e in recorder.writer.events if e["kind"] == "observation_unresolved"]
            self.assertEqual(len(events), 2)
            ids = events[0]["payload"]["visible_track_ids"]
            self.assertEqual(events[1]["payload"]["visible_track_ids"], [ids[3], ids[0], ids[2]])
            self.assertTrue(recorder.variable_opponent_layout)
            self.assertEqual(recorder.writer.state["players"]["them"], initial)
            self.assertTrue(verify_bundle(recorder.writer.bundle())["valid"])
