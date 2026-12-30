"""Synthetic contracts and existing fixture checks for field/panel observers."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from gil_replay.detail_panels import (
    PanelAnchor,
    PanelField,
    PanelObservation,
    PanelSpec,
    PanelTarget,
    PanelTracker,
    observe_panel,
)
from gil_replay.field_objects import Zone
from gil_replay.field_tracking import (
    FieldFact,
    FieldSlot,
    FieldTracker,
    observe_calibrated_zones,
    observe_phone_field,
)
from gil_replay.observation_profile import load_observation_profile


class FieldTrackingTests(unittest.TestCase):
    def test_visibility_refinement_replacement_and_removal(self):
        key = FieldSlot("opponent", "support", 0)
        other = FieldSlot("player", "summon", 1)
        tracker = FieldTracker(750)
        first = FieldFact(key, True)
        summon = FieldFact(other, True, uses=2, visual_key="pearl")
        self.assertEqual(tracker.push(0, (first, summon)), ())
        updates = tracker.push(250, (first, summon))
        self.assertEqual([u.kind for u in updates], ["appeared", "appeared"])
        self.assertEqual(tracker.push(500, ()), ())
        identified = FieldFact(key, True, card_id=123)
        self.assertEqual(tracker.push(750, (identified,)), ())
        self.assertEqual(tracker.push(1000, (identified,))[0].kind, "updated")
        changed = FieldFact(key, True, card_id=456, uses=1)
        self.assertEqual(tracker.push(1250, (changed,)), ())
        self.assertEqual(tracker.push(1500, (changed,))[0].kind, "replaced")
        empty = FieldFact(key, False)
        self.assertEqual(tracker.push(1750, (empty,)), ())
        self.assertEqual(tracker.push(2000, (empty,))[0].kind, "removed")
        self.assertEqual(tracker.push(2250, (empty,)), ())
        self.assertTrue(tracker.state[other].present)

    def test_conflicts_gaps_and_counter_are_independent(self):
        key = FieldSlot("player", "combat_status", 2)
        tracker = FieldTracker(750)
        a = FieldFact(key, True, uses=2, visual_key="shield")
        b = FieldFact(key, True, uses=1, visual_key="shield")
        self.assertEqual(tracker.push(0, (a,)), ())
        self.assertEqual(tracker.push(250, (a, b)), ())
        self.assertEqual(tracker.push(500, (a,)), ())
        self.assertEqual(tracker.push(1500, (a,)), ())
        self.assertEqual(tracker.push(1750, (a,))[0].kind, "appeared")
        self.assertEqual(tracker.push(2000, (b,)), ())
        self.assertEqual(tracker.push(2250, (b,))[0].after.uses, 1)
        self.assertEqual(tracker.push(2250, (FieldFact(key, False),)), ())

    def test_board_gate_and_calibrated_zone(self):
        rng = np.random.default_rng(3)
        frame = rng.integers(0, 256, (360, 772, 3), dtype=np.uint8)
        key = FieldSlot("opponent", "combat_status", 0)
        zone = Zone("opponent", "combat_status", (20, 20, 20, 20),
                    occupied=frame[20:40, 20:40].copy())
        self.assertEqual(observe_calibrated_zones(frame, {key: zone}, board_verified=False), ())
        self.assertEqual(observe_calibrated_zones(frame, {key: zone}, board_verified=True),
                         (FieldFact(key, True),))
        self.assertEqual(observe_phone_field(frame, board_verified=False), ())

    def test_phone_adapter_preserves_unknown_and_binds_both_sides(self):
        slots = {("ours", "support", 1): ("timmie", 2),
                 ("opponent", "summon", 2): ("pearl", 1),
                 ("opponent", "support", 1): (None, None),
                 ("ours", "summon", 1): ("empty", None)}
        with patch("gil_replay.phone_objects.read_slots", return_value=slots):
            rows = observe_phone_field(np.zeros((360, 772, 3), dtype=np.uint8),
                                       board_verified=True)
        self.assertEqual(len(rows), 3)
        self.assertIn(FieldFact(FieldSlot("player", "support", 0), True,
                                uses=2, visual_key="timmie"), rows)
        self.assertIn(FieldFact(FieldSlot("opponent", "summon", 1), True,
                                uses=1, visual_key="pearl"), rows)


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(8).integers(0, 256, (360, 772, 3), dtype=np.uint8)

    def anchor(self, x, y):
        return PanelAnchor((x, y, 20, 20), self.frame[y:y+20, x:x+20].copy())

    def test_classification_fields_and_target_need_independent_evidence(self):
        target = PanelTarget("opponent", "character", 2)
        anchor = self.anchor(90, 90)
        spec = PanelSpec("character", (self.anchor(10, 10), self.anchor(40, 40)),
                         (PanelField("hp", anchor.box, ((7, anchor.image),)),),
                         target=target, target_anchor=self.anchor(130, 130))
        observed = observe_panel(self.frame, (spec,))
        self.assertEqual(observed, PanelObservation("character", target, fields=(("hp", 7),)))
        masked = self.frame.copy()
        masked[130:150, 130:150] = 0
        self.assertIsNone(observe_panel(masked, (spec,)).target)
        masked[90:110, 90:110] = 0
        self.assertEqual(observe_panel(masked, (spec,)).fields, ())

    def test_ambiguous_panels_and_values_are_not_resolved(self):
        anchors = (self.anchor(10, 10), self.anchor(40, 40))
        spec = PanelSpec("support", anchors)
        self.assertIsNone(observe_panel(self.frame, (spec, PanelSpec("action", anchors))))
        field = PanelField("uses", anchors[0].box, ((1, anchors[0].image), (2, anchors[0].image)))
        self.assertEqual(observe_panel(self.frame, (PanelSpec("effect", anchors, (field,)),)).fields, ())
        with patch("gil_replay.detail_panels.character_detail_panel", return_value=False), \
             patch("gil_replay.detail_panels.card_panel", return_value=False):
            self.assertIsNone(observe_panel(self.frame, (PanelSpec("skill", (anchors[0],)*2),)))

    def test_open_close_never_emits_action(self):
        tracker = PanelTracker(750)
        panel = PanelObservation("support", fields=(("uses", 2),))
        self.assertIsNone(tracker.push(0, panel))
        self.assertEqual(tracker.push(250, panel), panel)
        self.assertIsNone(tracker.push(500, panel))
        self.assertIsNone(tracker.push(750, None))
        self.assertIsNone(tracker.push(1000, panel))
        self.assertEqual(tracker.push(1250, panel), panel)

    def test_existing_character_panel_fixture(self):
        path = Path(__file__).parent / "fixtures" / "phone-character-detail.png"
        with Image.open(path) as image:
            frame = np.asarray(image.convert("RGB"))
        self.assertEqual(observe_panel(frame), PanelObservation("character"))


class ProfileTests(unittest.TestCase):
    def test_reject_duplicate_json_keys_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            for raw in ('{"schema":"gil.observation-calibration.v1","schema":"other"}',
                        '{"schema":"gil.observation-calibration.v1","zones":NaN}'):
                path.write_text(raw, encoding="utf8")
                with self.assertRaises(ValueError):
                    load_observation_profile(path)

    def test_reject_invalid_character_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.fromarray(np.random.default_rng(4).integers(
                0, 256, (20, 20, 3), dtype=np.uint8)).save(root / "crop.png")
            anchor = {"box": [10, 10, 20, 20], "image": "crop.png"}
            panel = {"kind": "character", "anchors": [anchor,
                {"box": [40, 10, 20, 20], "image": "crop.png"}],
                "target": {"side": "opponent", "kind": "character", "slot": 3},
                "target_anchor": anchor}
            path = root / "profile.json"
            path.write_text(json.dumps({"schema": "gil.observation-calibration.v1",
                                        "panels": [panel]}), encoding="utf8")
            with self.assertRaises(ValueError):
                load_observation_profile(path)

    def test_load_and_reject_unsafe_references(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pixels = np.random.default_rng(1).integers(0, 256, (20, 20, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(root / "crop.png")
            anchor = {"box": [10, 10, 20, 20], "image": "crop.png"}
            data = {
                "schema": "gil.observation-calibration.v1",
                "panels": [{"kind": "support", "anchors": [anchor,
                    {"box": [40, 10, 20, 20], "image": "crop.png"}]}],
                "zones": [{"side": "opponent", "kind": "combat_status", "slot": 0,
                           "box": [10, 10, 20, 20], "occupied": "crop.png"}],
            }
            path = root / "profile.json"
            path.write_text(json.dumps(data), encoding="utf8")
            profile = load_observation_profile(path)
            self.assertEqual(profile.panels[0].kind, "support")
            self.assertIn(FieldSlot("opponent", "combat_status", 0), profile.zones)
            data["panels"][0]["anchors"][0]["image"] = "../crop.png"
            path.write_text(json.dumps(data), encoding="utf8")
            with self.assertRaises(ValueError):
                load_observation_profile(path)

    def test_reject_duplicate_slots_and_invalid_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            row = {"side": "player", "kind": "support", "slot": 0, "box": [770, 0, 20, 20]}
            path.write_text(json.dumps({"schema": "gil.observation-calibration.v1", "zones": [row]}),
                            encoding="utf8")
            with self.assertRaises(ValueError):
                load_observation_profile(path)
