import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

from gil_replay.character_tracking import CharacterFact
from gil_replay.character_vision import character_fact_region
from gil_replay.presence import normalize_viewport
from gil_replay.spatial import SpatialLog, frame_elements, phone_field_elements, source_crop


class SpatialTests(unittest.TestCase):
    def test_recognized_controls_project_to_source_pixels(self):
        path = Path(__file__).parent / "fixtures" / "encounter" / "surrender_confirm.png"
        with Image.open(path) as image:
            canonical = np.asarray(image.convert("RGB").resize((960, 444)))
        geometry = frame_elements(
            canonical, phase=None, details={}, field_dice=None, presentation=None,
            roster=None, hand=None, tuning=None, banner=None, crop=(0, 0, 772, 360),
            zoom=None, source_size=(772, 360))
        controls = [e for e in geometry["elements"] if e["kind"] == "control"]
        self.assertEqual([e["identity"] for e in controls], ["cancel", "confirm"])
        self.assertEqual(controls[1]["source_box"], [394, 257, 548, 284])

    def test_hand_edges_are_distinguished_from_sample_regions(self):
        geometry = frame_elements(
            np.zeros((444, 960, 3), dtype=np.uint8), phase=None, details={},
            field_dice=None, presentation=None, roster=None,
            hand=[dict(slot=0, region=[.4, .69, .5, .99])],
            hand_count=dict(edge_positions=[.41, .48]), tuning=None, banner=None,
            crop=(0, 0, 960, 444), zoom=None, source_size=(960, 444), controls=False)
        card = geometry["elements"][0]
        self.assertEqual(card["basis"], "detected_vertical_edges")
        self.assertEqual(card["canonical_region"], [.41, .69, .48, .99])

    def test_crop_matches_normalization(self):
        rng = np.random.default_rng(9)
        for shape, viewport in (((500, 1100), None), ((600, 800), (30, 40, 770, 560)),
                                ((360, 772), None)):
            frame = rng.integers(20, 255, (*shape, 3), dtype=np.uint8)
            content = (12, 15, shape[1]-12, shape[0]-15)
            x, y, right, bottom = source_crop(frame, viewport, content)
            expected = np.asarray(Image.fromarray(frame[y:bottom, x:right]).resize(
                (960, 444), Image.Resampling.BILINEAR))
            np.testing.assert_array_equal(
                normalize_viewport(frame, viewport, content_bounds=content), expected)

    def test_zoom_maps_to_source_and_links_evidence(self):
        geometry = frame_elements(
            np.zeros((444, 960, 3), dtype=np.uint8), phase=None,
            details={"hand_cards": [{"slot": 0, "region": [.4, .4, .6, .6]}]},
            field_dice=None, presentation=None, roster=None, hand=None, tuning=None,
            banner=None, crop=(10, 20, 970, 464), zoom=(1.25, 1.0),
            source_size=(1000, 500), controls=False)
        self.assertEqual(geometry["elements"][0]["source_box"], [370., 197.6, 610., 286.4])
        writer = SimpleNamespace(
            observations=[dict(id="obs-0000", at_ms=100, region=[.39, .39, .61, .61])],
            events=[dict(seq=0, at_ms=150, evidence=["obs-0000"])])
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "spatial.ndjson"
            log = SpatialLog(path)
            log.frame(100, geometry)
            log.sync("match", writer)
            log.sync("match", writer)
            log.close()
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1]["element_ids"], ["e0"])
        self.assertIsNone(rows[2]["frame_id"])
        self.assertEqual(rows[2]["evidence"][0]["element_ids"], ["e0"])

    def test_character_fact_links_match_side_slot_field_and_value(self):
        facts = (
            CharacterFact("player", 1, "energy", 2, 3),
            CharacterFact("opponent", 1, "hp", 8),
            CharacterFact("opponent", 1, "active", 1),
        )
        geometry = frame_elements(
            np.zeros((444, 960, 3), dtype=np.uint8), phase=None, details={},
            field_dice=None, presentation=None, roster=None, hand=None,
            tuning=None, banner=None, crop=(0, 0, 772, 360), zoom=None,
            source_size=(772, 360), controls=False, character_state=facts,
        )
        self.assertEqual(geometry["elements"][0]["source_box"], [410, 208, 420, 254])
        self.assertEqual(geometry["elements"][1]["basis"], "calibrated_sample_envelope")
        self.assertEqual(geometry["elements"][1]["canonical_region"], character_fact_region(facts[1]))
        writer = SimpleNamespace(
            observations=[dict(
                id="obs-0000", at_ms=100, kind="character_state",
                value=dict(actor_side="opponent", slot=1, field="hp", value=8),
                region=character_fact_region(facts[1]),
            )],
            events=[dict(seq=0, at_ms=100, evidence=["obs-0000"])],
        )
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "spatial.ndjson"
            log = SpatialLog(path)
            log.frame(100, geometry)
            log.sync("match", writer)
            log.close()
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(rows[1]["element_ids"], ["e1"])
        self.assertEqual(rows[2]["evidence"][0]["element_ids"], ["e1"])

    def test_phone_projection_omits_unknowns(self):
        field = dict(dice=dict(verified=True, slots=["hydro", None]), roster=[123, None],
                     field_objects={"ours": [dict(kind="summon", slot=1, key="test")],
                                    "opponent": []})
        elements = phone_field_elements(field, (307, 386, 465))["elements"]
        self.assertEqual([e["kind"] for e in elements], ["field_die", "character", "summon"])
        self.assertEqual(elements[-1]["source_box"], [542, 207, 579, 254])
