"""Replay integration of independently confirmed passive observations."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from gil_replay.boundaries import BoundaryEvent
from gil_replay.character_items import ItemObservation
from gil_replay.character_tracking import CharacterFact
from gil_replay.combat_cues import CombatCueObservation
from gil_replay.detail_panels import PanelObservation, PanelSpec, PanelTarget
from gil_replay.field_tracking import FieldFact, FieldSlot, FieldTracker, fuse_field_facts
from gil_replay.ledger import verify_bundle
from gil_replay.observation_pipeline import ExtendedFrame, observe_extended
from gil_replay.observation_profile import ObservationProfile
from gil_replay.recorder import MatchRecorder


class ExtendedIntegrationTests(unittest.TestCase):
    def test_unidentified_field_counter_does_not_update_old_identity(self):
        tracker = FieldTracker(750)
        key = FieldSlot("player", "support", 0)
        known = FieldFact(key, True, card_id=12, uses=2)
        tracker.push(0, (known,))
        tracker.push(250, (known,))
        unknown = FieldFact(key, True, uses=1)
        tracker.push(500, (unknown,))
        self.assertFalse(tracker.push(750, (unknown,)))
        self.assertEqual(tracker.state[key].uses, 2)

    def test_bound_panel_refines_only_explicit_fields(self):
        frame = np.zeros((360, 772, 3), dtype=np.uint8)
        profile = ObservationProfile((PanelSpec("character", ()),), {})
        panel = PanelObservation("character", PanelTarget("opponent", "character", 1),
                                 fields=(("hp", 7), ("status", "freeze"),
                                         ("equipment", "artifact:unknown")))
        with patch("gil_replay.observation_pipeline.observe_panel", return_value=panel):
            result = observe_extended(frame, (), board_verified=False, profile=profile)
        self.assertEqual(result.characters, (CharacterFact("opponent", 1, "hp", 7),))
        self.assertEqual({item.key for item in result.items}, {"freeze", "artifact"})
        self.assertTrue(all(item.card_id is None for item in result.items))

    def test_field_fusion_preserves_conflicts(self):
        key = FieldSlot("player", "support", 0)
        presence = FieldFact(key, True)
        identity = FieldFact(key, True, card_id=12, uses=2)
        self.assertEqual(fuse_field_facts((presence, identity)), (identity,))
        conflict = FieldFact(key, False)
        self.assertEqual(set(fuse_field_facts((identity, conflict))), {identity, conflict})

    def test_combat_cue_is_deduplicated_without_applying_hp_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = MatchRecorder(
                output_directory=root, journal_path=root / "journal.jsonl", session_id="test",
                match_number=1, observer_id="us", opponent_id="them", source="synthetic", fps=4,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            cue = CombatCueObservation("hit", "damage_number", 2, (10, 10, 20, 20), 0.95,
                                       target=("player", 0))
            for at_ms in (0, 250, 500):
                recorder.record_extended(at_ms, ExtendedFrame(cues=(cue,)))
            hp = (CharacterFact("player", 0, "hp", 6),)
            recorder.record_character_state(750, hp)
            recorder.record_character_state(1000, hp)
            events = recorder.writer.events
            self.assertEqual(sum(e["kind"] == "observation_unresolved" for e in events), 1)
            self.assertFalse(any(e["kind"] == "damage" for e in events))
            self.assertEqual(recorder.writer.state["players"]["us"]["characters"]
                             ["us.character_1"]["hp"], 6)
            self.assertTrue(verify_bundle(recorder.writer.bundle())["valid"])

    def test_confirmed_field_items_panel_and_health_context(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = MatchRecorder(
                output_directory=root, journal_path=root / "journal.jsonl", session_id="test",
                match_number=1, observer_id="us", opponent_id="them", source="synthetic", fps=4,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            shield = ItemObservation("player", 0, "status", "shield", True, shield=2)
            support = FieldFact(FieldSlot("opponent", "support", 0), True, 100, 2)
            panel = PanelObservation("character", PanelTarget("player", "character", 0),
                                     fields=(("hp", 8),))
            observation = ExtendedFrame(items=(shield,), field=(support,), panel=panel)
            hp = (CharacterFact("player", 0, "hp", 8),)
            for at_ms in (0, 250):
                recorder.record_character_state(at_ms, hp)
                recorder.record_extended(at_ms, observation)
            lower = (CharacterFact("player", 0, "hp", 6),)
            for at_ms in (500, 750):
                recorder.record_character_state(at_ms, lower)
                recorder.record_extended(at_ms, ExtendedFrame())
            events = recorder.writer.events
            self.assertEqual(sum(e["kind"] == "character_status_set" for e in events), 1)
            self.assertEqual(sum(e["kind"] == "support_set" for e in events), 1)
            health = [e for e in events if e["kind"] == "character_state_observed"
                      and e["payload"].get("hp") == 6][0]
            self.assertEqual(health["payload"]["health_observation"]["net_change"], -2)
            self.assertIsNone(health["payload"]["health_observation"]["cause"])
            self.assertTrue(health["payload"]["context_observations"])
            self.assertFalse(any(e["kind"] in ("damage", "healing") for e in events))
            self.assertTrue(verify_bundle(recorder.writer.bundle())["valid"])

    def test_unverified_board_never_reads_field_or_items(self):
        frame = np.zeros((360, 772, 3), dtype=np.uint8)
        with patch("gil_replay.observation_pipeline.observe_phone_field", return_value=()) as read:
            result = observe_extended(frame, (), board_verified=False)
        self.assertFalse(result.field)
        self.assertFalse(result.items)
        self.assertFalse(read.call_args.kwargs["board_verified"])
