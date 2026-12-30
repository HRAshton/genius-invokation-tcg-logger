import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from gil_replay.character_item_profile import load_item_profile
from gil_replay.character_item_vision import _count


class CountDigitProfileTests(unittest.TestCase):
    def test_opt_in_profile_reads_unseen_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            masks = {}
            for digit in range(10):
                mask = np.zeros((40, 56), np.uint8)
                cv2.putText(mask, str(digit), (4, 32), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
                Image.fromarray(mask).save(root / f"{digit}.png")
                masks[str(digit)] = [f"{digit}.png"]
            config = {"schema_version": 1, "zones": [{
                "side": "player", "slot": 0, "required_active_slot": 0,
                "kind": "status", "key": "shield", "box": [0, 0, 56, 40], "occupied": "1.png",
                "shield": {"box": [20, 20, 56, 40], "digits": {
                    "templates": masks, "threshold": 200, "bright": True,
                    "min_score": .7, "min_margin": .04}}}]}
            path = root / "profile.json"
            path.write_text(json.dumps(config), encoding="utf8")
            region = load_item_profile(path)[0].shield
            frame = np.zeros((360, 772, 3), np.uint8)
            tile = np.zeros((40, 56), np.uint8)
            cv2.putText(tile, "17", (4, 32), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
            frame[20:60, 20:76] = tile[:, :, None]
            self.assertEqual(_count(frame, region), 17)
