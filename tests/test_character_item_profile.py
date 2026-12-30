import json
import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np
from PIL import Image

from gil_replay.character_item_profile import ItemProfileError, load_item_profile
from gil_replay.character_item_vision import observe_character_items


class ItemProfileTests(TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.profile = self.root / "profile.json"
        self.image = np.random.default_rng(12).integers(0, 256, (12, 12, 3), dtype=np.uint8)
        Image.fromarray(self.image).save(self.root / "crop.png")
        self.zone = dict(side="player", slot=1, kind="weapon", key="weapon", box=[10, 10, 12, 12],
                         occupied="crop.png", required_active_slot=0)

    def write(self, zones):
        self.profile.write_text(json.dumps(dict(schema_version=1, zones=zones)), encoding="utf-8")

    def test_load_and_gate_by_verified_active_slot(self):
        self.write([self.zone, dict(self.zone, required_active_slot=1)])
        zones = load_item_profile(self.profile)
        self.assertFalse(zones[0].occupied.flags.writeable)
        frame = np.zeros((360, 772, 3), dtype=np.uint8)
        frame[10:22, 10:22] = self.image
        self.assertFalse(observe_character_items(frame, zones))
        observed = observe_character_items(frame, zones, active_slots={"player": 1})
        self.assertEqual(len(observed), 1)
        self.assertTrue(observed[0].present)
        self.assertFalse(observe_character_items(frame, zones, active_slots={"opponent": 1}))

    def test_reject_invalid_fields_geometry_and_duplicate_locations(self):
        for change in ({"slot": True}, {"slot": 3}, {"side": "other"}, {"kind": "summon"},
                       {"key": "artifact"}, {"box": [-1, 0, 12, 12]}, {"box": [0, 0, 773, 1]},
                       {"required_active_slot": None}, {"required_active_slot": True},
                       {"unknown": 1}, {"allowed_card_ids": ["100"]},
                       {"uses": {"box": [0, 0, 1, 1], "references": {"-1": "crop.png"}}}):
            with self.subTest(change=change):
                self.write([dict(self.zone, **change)])
                with self.assertRaises(ItemProfileError):
                    load_item_profile(self.profile)
        self.write([self.zone, self.zone])
        with self.assertRaises(ItemProfileError):
            load_item_profile(self.profile)

    def test_reject_escaping_paths_and_bad_image_dimensions(self):
        for path in ("../crop.png", "..\\crop.png", "/crop.png", "C:\\crop.png", "file.png:stream",
                     "missing.png"):
            with self.subTest(path=path):
                self.write([dict(self.zone, occupied=path)])
                with self.assertRaises(ItemProfileError):
                    load_item_profile(self.profile)
        self.write([dict(self.zone, box=[10, 10, 11, 12])])
        with self.assertRaises(ItemProfileError):
            load_item_profile(self.profile)

    def test_reject_duplicate_json_keys_constants_and_oversized_profile(self):
        for text in ('{"schema_version":1,"schema_version":1,"zones":[]}',
                     '{"schema_version":NaN,"zones":[]}', " " * (256 * 1024 + 1)):
            self.profile.write_text(text, encoding="utf-8")
            with self.assertRaises(ItemProfileError):
                load_item_profile(self.profile)
