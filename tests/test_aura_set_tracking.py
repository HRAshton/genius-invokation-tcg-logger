"""Synthetic contract tests: these do not validate full-strip vision."""
import tempfile
import unittest
from pathlib import Path

from gil_replay.boundaries import BoundaryEvent
from gil_replay.character_tracking import CharacterFact, CharacterStateTracker
from gil_replay.ledger import verify_bundle
from gil_replay.recorder import MatchRecorder


def complete(*elements):
    return CharacterFact("opponent", 1, "aura_set", tuple(sorted(elements)))


class AuraSetTrackingTests(unittest.TestCase):
    def test_multiple_positive_icons_remain_partial_evidence(self):
        tracker = CharacterStateTracker(750)
        cryo = CharacterFact("opponent", 1, "aura", "cryo")
        hydro = CharacterFact("opponent", 1, "aura", "hydro")
        self.assertEqual(tracker.push(0, (hydro, cryo)), ())
        self.assertEqual(tracker.push(250, (hydro, cryo)), (cryo, hydro))
        self.assertEqual(tracker.push(500, (hydro, complete("hydro"))), ())
        self.assertEqual(tracker.push(750, (hydro, complete("hydro"))), (complete("hydro"),))

    def test_complete_empty_is_distinct_from_unknown_and_needs_consensus(self):
        tracker = CharacterStateTracker(750)
        both = complete("cryo", "hydro")
        empty = complete()
        self.assertEqual(tracker.push(0, (both,)), ())
        self.assertEqual(tracker.push(250, (both,)), (both,))
        self.assertEqual(tracker.push(500, ()), ())
        self.assertEqual(tracker.push(750, (empty,)), ())
        self.assertEqual(tracker.push(1000, (empty,)), (empty,))
        self.assertEqual(tracker.push(1250, (both,)), ())
        self.assertEqual(tracker.push(1500, (both,)), (both,))

    def test_invalid_complete_sets_are_rejected(self):
        tracker = CharacterStateTracker(750)
        bad = (
            CharacterFact("opponent", 1, "aura_set", "hydro"),
            CharacterFact("opponent", 1, "aura_set", ("hydro", "cryo")),
            complete("hydro", "hydro"),
            complete("unknown"),
            CharacterFact("opponent", 1, "aura_set", ("hydro",), 2),
        )
        self.assertEqual(tracker.push(0, bad), ())
        self.assertEqual(tracker.push(250, bad), ())

    def test_conflict_and_compatible_positive_evidence(self):
        tracker = CharacterStateTracker(750)
        both = complete("cryo", "hydro")
        positive = CharacterFact("opponent", 1, "aura", "hydro")
        conflict = CharacterFact("opponent", 1, "aura", "pyro")
        self.assertEqual(tracker.push(0, (both, positive)), ())
        self.assertEqual(tracker.push(250, (both, positive)), (both,))
        self.assertEqual(tracker.push(500, (both, conflict)), ())
        self.assertEqual(tracker.push(750, (both, conflict)), ())
        self.assertEqual(tracker.push(1000, (both, complete(), positive)), ())
        self.assertEqual(tracker.push(1250, (both, complete(), positive)), ())
        self.assertEqual(tracker.push(1500, (both,)), ())
        self.assertEqual(tracker.push(1750, (both,)), (both,))

    def test_replay_sets_removal_reappearance_and_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = MatchRecorder(
                output_directory=root, journal_path=root / "journal.jsonl",
                session_id="test", match_number=1, observer_id="us", opponent_id="them",
                source="synthetic", fps=4,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )

            def auras():
                return recorder.writer.state["players"]["them"]["characters"]["them.character_2"]["auras"]

            both = complete("cryo", "hydro")
            hydro = complete("hydro")
            empty = complete()
            positive = CharacterFact("opponent", 1, "aura", "hydro")
            self.assertIsNone(auras())
            for at_ms, facts, expected in (
                (0, (both,), ["cryo", "hydro"]),
                (500, (), ["cryo", "hydro"]),
                (1000, (positive,), ["cryo", "hydro"]),
                (1500, (hydro,), ["hydro"]),
                (2000, (empty,), []),
                (2500, (), []),
                (3000, (hydro,), ["hydro"]),
                (3500, (hydro,), ["hydro"]),
            ):
                recorder.record_character_state(at_ms, facts)
                recorder.record_character_state(at_ms + 250, facts)
                self.assertEqual(auras(), expected)
            events = [e for e in recorder.writer.events if e["kind"] == "auras_set"]
            self.assertEqual([e["payload"]["auras"] for e in events],
                             [["cryo", "hydro"], ["hydro"], [], ["hydro"]])
            self.assertTrue(all(e["evidence"] for e in events))
            observed = [o for o in recorder.writer.observations
                        if o["kind"] == "character_state"]
            self.assertEqual([o["value"]["value"] for o in observed],
                             [["cryo", "hydro"], ["hydro"], [], ["hydro"]])
            self.assertTrue(all(o["value"]["scope"] == "complete_set" for o in observed))
            self.assertFalse(any(e["kind"] in {"damage", "healing", "observation_unresolved"}
                                 for e in recorder.writer.events))
            self.assertTrue(verify_bundle(recorder.writer.bundle())["valid"])
