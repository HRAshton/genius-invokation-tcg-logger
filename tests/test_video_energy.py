import unittest
from pathlib import Path

import cv2
import numpy as np

from gil_replay.video_energy import read_energy

FIXTURES = Path(__file__).parent / "fixtures" / "video_actions"


class VideoEnergyTests(unittest.TestCase):
    def test_reviewed_pips(self):
        cases = {
            "4-before": [(213, 1), (225, 1), (225, 0)],
            "7-before": [(225, 0), (213, 0), (225, 0)],
            "3-before": [(213, 1), (225, 1), (225, 0)],
            "5-85": [(213, 0), (225, 1), (225, 0)],
            "6-310": [(213, 1), (225, 0), (225, 0)],
            "2-205": [(225, 1), (213, 1), (225, 0)],
        }
        for name, values in cases.items():
            image = cv2.cvtColor(cv2.imread(str(FIXTURES / f"{name}.png")), cv2.COLOR_BGR2RGB)
            for x, (y, expected) in zip((338, 415, 493), values, strict=False):
                with self.subTest(name=name, x=x):
                    result = read_energy(image, [(x, y), (x, y+12)])
                    self.assertEqual(result["energy"], expected, result)

    def test_invalid_frame_abstains(self):
        self.assertIsNone(read_energy(None, [(338, 213)])["energy"])
        self.assertIsNone(read_energy(np.zeros((360, 772, 3), np.float32),
                                      [(338, 213)])["energy"])


if __name__ == "__main__":
    unittest.main()
