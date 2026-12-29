import unittest
from pathlib import Path

import cv2
import numpy as np

from catalog_fixtures import require_snapshot_files

from gil_replay.local_catalog import rgb_templates
from gil_replay.preview_roster import read_four_preview

FIXTURES = Path(__file__).parent / "fixtures"


def rgb(name):
    return cv2.cvtColor(cv2.imread(str(FIXTURES / name)), cv2.COLOR_BGR2RGB)




class FourPreviewTests(unittest.TestCase):
    def test_calibrated_npc_and_own_roster(self):
        require_snapshot_files(self, "character_faces.npz")
        result = read_four_preview(rgb("phone-preview-four.png"), rgb("phone-preview.png"),
                                   rgb_templates("characters"))
        self.assertTrue(result["verified"])
        self.assertEqual([r["npc_key"] for r in result["opponent"]],
                         ["electro_abyss_mage", "winged_dendroshroom"] * 2)
        self.assertEqual([r["id"] for r in result["ours"]], [2201, 1401, 1304])

    def test_unknown_frame(self):
        refs = {1: np.zeros((106, 60, 3), np.uint8),
                2: np.full((106, 60, 3), 255, np.uint8)}
        result = read_four_preview(np.zeros((360, 772, 3), np.uint8),
                                   rgb("phone-preview.png"), refs)
        self.assertFalse(result["verified"])

    def test_timaeus_with_duplicate_slimes(self):
        require_snapshot_files(self, "character_faces.npz")
        frame = rgb("phone-preview-timaeus.png")
        result = read_four_preview(frame, rgb("phone-preview.png"), rgb_templates("characters"))
        self.assertTrue(result["verified"])
        self.assertEqual([r["npc_key"] for r in result["opponent"]],
                         ["hydro_slime", "cryo_hilichurl_shooter",
                          "hydro_slime", "thunderaxe_mitachurl"])
        frame[57:133, 243:293] = 0
        result = read_four_preview(frame, rgb("phone-preview.png"), rgb_templates("characters"))
        self.assertFalse(result["verified"])
