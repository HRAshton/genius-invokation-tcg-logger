"""Local aura calibration validation and containment tests."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay.aura_profile import AuraProfileError, load_aura_profile
from gil_replay.aura_strip import observe_aura_strip


class AuraProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.frame = np.random.default_rng(42).integers(0, 256, (360, 772, 3), dtype=np.uint8)
        Image.fromarray(self.frame[90:111, 90:111]).save(self.root / "empty.png")
        self.path = self.root / "profile.json"
        self.data = {
            "schema": "gil.aura-calibration.v1",
            "strips": [{"side": "player", "slot": 0, "active": True, "complete": True,
                        "expected_positions": 1,
                        "positions": [{"center": [100, 100], "empty": ["empty.png"]}]}],
        }

    def save(self):
        self.path.write_text(json.dumps(self.data), encoding="utf8")

    def test_load_and_observe(self):
        self.save()
        profiles = load_aura_profile(self.path)
        self.assertEqual(list(profiles), [("player", 0, True)])
        calibration = profiles[("player", 0, True)]
        self.assertEqual(observe_aura_strip(self.frame, "player", 0, calibration).value, ())
        self.assertFalse(calibration.positions[0].empty_references[0].flags.writeable)

    def test_paths_cannot_escape_profile_directory(self):
        for path in ("../empty.png", "..\\empty.png", "C:\\empty.png", "/empty.png",
                     "\\\\server\\share\\empty.png", "missing.png"):
            self.data["strips"][0]["positions"][0]["empty"] = [path]
            self.save()
            with self.assertRaises(AuraProfileError):
                load_aura_profile(self.path)

    def test_requires_complete_nonoverlapping_valid_geometry(self):
        self.data["strips"][0]["complete"] = False
        self.save()
        with self.assertRaises(AuraProfileError):
            load_aura_profile(self.path)
        self.data["strips"][0]["complete"] = True
        self.data["strips"][0]["expected_positions"] = 2
        self.data["strips"][0]["positions"].append({"center": [110, 100], "empty": ["empty.png"]})
        self.save()
        with self.assertRaises(AuraProfileError):
            load_aura_profile(self.path)

    def test_rejects_duplicate_keys_and_strips(self):
        self.path.write_text('{"schema":"x","schema":"y","strips":[]}', encoding="utf8")
        with self.assertRaises(AuraProfileError):
            load_aura_profile(self.path)
        self.data["strips"].append(self.data["strips"][0])
        self.save()
        with self.assertRaises(AuraProfileError):
            load_aura_profile(self.path)

    def test_rejects_wrong_size_and_textureless_references(self):
        Image.fromarray(np.zeros((21, 21, 3), np.uint8)).save(self.root / "flat.png")
        Image.fromarray(np.zeros((20, 21, 3), np.uint8)).save(self.root / "small.png")
        for name in ("flat.png", "small.png"):
            self.data["strips"][0]["positions"][0]["empty"] = [name]
            self.save()
            with self.assertRaises(AuraProfileError):
                load_aura_profile(self.path)
