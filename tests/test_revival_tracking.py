"""Synthetic revival sequences, not empirical revival recognition."""
import tempfile
import unittest
from pathlib import Path

from gil_replay.boundaries import BoundaryEvent
from gil_replay.character_tracking import CharacterFact, CharacterStateTracker, Side
from gil_replay.ledger import verify_bundle
from gil_replay.recorder import MatchRecorder


class RevivalTrackingTests(unittest.TestCase):
    def test_zero_and_conflicting_hp_break_living_fact_consensus(self):
        tracker = CharacterStateTracker(750)
        active = CharacterFact("player", 0, "active", 1)
        energy = CharacterFact("player", 0, "energy", 1)
        aura = CharacterFact("player", 0, "aura", "hydro")
        zero = CharacterFact("player", 0, "hp", 0)
        alive = CharacterFact("player", 0, "hp", 5)
        other = CharacterFact("opponent", 0, "hp", 6)
        self.assertEqual(tracker.push(0, (active, energy, aura, other)), ())
        self.assertEqual(tracker.push(250, (zero, active, energy, aura, other)), (other,))
        self.assertEqual(set(tracker.push(500, (zero, active, energy, aura, other))),
                         {zero, other})
        self.assertEqual(tracker.push(750, (zero, alive, active, energy, aura, other)), (other,))
        self.assertEqual(tracker.push(1000, (alive, active, energy, aura, other)), (other,))
        self.assertEqual(set(tracker.push(1250, (alive, active, energy, aura, other))),
                         {alive, active, energy, aura, other})

    def test_both_sides_revival_requires_adjacent_positive_hp(self):
        cases: tuple[tuple[Side, str], ...] = (("player", "us"), ("opponent", "them"))
        for side, actor in cases:
            with self.subTest(side=side), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                recorder = MatchRecorder(
                    output_directory=root, journal_path=root / "journal.jsonl",
                    session_id="test", match_number=1, observer_id="us", opponent_id="them",
                    source="synthetic", fps=4,
                    boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
                )
                character_id = f"{actor}.character_2"
                zero = CharacterFact(side, 1, "hp", 0)
                alive = CharacterFact(side, 1, "hp", 5)
                energy = CharacterFact(side, 1, "energy", 1)
                active = CharacterFact(side, 1, "active", 1)
                for at_ms, facts in (
                    (0, (zero,)), (250, (zero,)),
                    (500, (energy, active)), (750, (energy, active)),
                    (1000, (alive,)), (1250, ()),
                    (1500, (alive,)), (2500, (alive,)),
                ):
                    recorder.record_character_state(at_ms, facts)
                    if at_ms >= 250:
                        player = recorder.writer.state["players"][actor]
                        self.assertTrue(player["characters"][character_id]["defeated"])
                        self.assertIsNone(player["characters"][character_id]["energy"])
                        self.assertIsNone(player["active_character"])
                recorder.record_character_state(2750, (alive,))
                recorder.record_character_state(3000, (alive,))
                player = recorder.writer.state["players"][actor]
                self.assertEqual(player["characters"][character_id]["hp"], 5)
                self.assertFalse(player["characters"][character_id]["defeated"])
                self.assertIsNone(player["active_character"])
                revivals = [e for e in recorder.writer.events
                            if e["payload"].get("transition") == "observed_revival"]
                self.assertEqual(len(revivals), 1)
                self.assertEqual(revivals[0]["at_ms"], 2750)
                self.assertEqual(revivals[0]["kind"], "character_state_observed")
                self.assertEqual(revivals[0]["payload"]["previous_hp"], 0)
                self.assertEqual(revivals[0]["payload"]["character_id"], character_id)
                self.assertTrue(revivals[0]["evidence"])
                self.assertFalse(any(e["kind"] in {"damage", "healing", "active_character_changed"}
                                     for e in recorder.writer.events))
                self.assertTrue(verify_bundle(recorder.writer.bundle())["valid"])
