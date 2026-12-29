import unittest
from pathlib import Path

import cv2
import numpy as np

from gil_replay.video_hp import read_hp

FIXTURES = Path(__file__).parent / "fixtures" / "video_actions"


def frame(name):
    bgr = cv2.imread(str(FIXTURES / f"{name}.png"))
    if bgr is None:
        raise RuntimeError(name)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class VideoHPTests(unittest.TestCase):
    def test_manually_labeled_held_out_frames(self):
        cases = {
            "5-40": [(282,65,10),(359,50,10),(437,50,10),
                     (282,225,10),(359,210,10),(437,225,10)],
            "5-85": [(282,50,9),(359,50,10),(437,65,10),
                     (282,210,7),(359,225,10),(437,225,10)],
            "6-40": [(282,65,10),(359,50,10),(437,50,10),
                     (282,225,10),(359,210,10),(437,225,10)],
            "6-310": [(282,50,9),(359,50,2),(437,65,3),
                      (282,210,7),(359,225,4),(437,225,10)],
            "2-205": [(282,65,1),(437,50,10),(282,225,3),(359,210,8),(437,225,10)],
            "2-100": [(282,50,7),(359,65,None),(437,50,10),(282,210,None)],
        }
        for name, points in cases.items():
            image = frame(name)
            for x, y, expected in points:
                with self.subTest(name=name, x=x, y=y):
                    result = read_hp(image, x, y)
                    self.assertEqual(result["hp"], expected, result)

    def test_invalid_or_blank_abstains(self):
        for image, x, y in ((None, 282, 50), (frame("5-40"), 0, 0),
                            (np.zeros((360,772,3), np.uint8), 282, 50)):
            self.assertIsNone(read_hp(image, x, y)["hp"])


if __name__ == "__main__":
    unittest.main()
