import unittest
from pathlib import Path

import cv2
import numpy as np

from gil_replay.video_auras import read_aura

FIXTURES = Path(__file__).parent / "fixtures" / "video_actions"


class VideoAuraTests(unittest.TestCase):
    def test_reviewed_icons(self):
        cases = {
            "5-85": [(307, 30, "electro"), (307, 190, "pyro")],
            "6-310": [(307, 30, "electro"), (465, 45, "dendro")],
            "2-205": [(307, 205, "cryo")],
            "2-85": [(307, 30, "dendro"), (386, 205, "hydro")],
            "2-130": [(386, 205, "hydro")],
            "4-before": [(386, 45, "dendro")],
        }
        for name, points in cases.items():
            image = cv2.cvtColor(cv2.imread(str(FIXTURES / f"{name}.png")), cv2.COLOR_BGR2RGB)
            for x, y, expected in points:
                with self.subTest(name=name, x=x, y=y):
                    self.assertEqual(read_aura(image, x, y)["element"], expected)

    def test_blank_and_invalid_abstain(self):
        self.assertIsNone(read_aura(None, 307, 30)["element"])
        self.assertIsNone(read_aura(np.zeros((360, 772, 3), np.uint8), 307, 30)["element"])


if __name__ == "__main__":
    unittest.main()
