import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from gil_replay.encounter_ui import classify, observe, surrender_screen


FIXTURES = Path(__file__).parent / "fixtures" / "encounter"


def frame(name):
    return np.asarray(Image.open(FIXTURES / (name + ".png")).convert("RGB"))


class SurrenderTests(unittest.TestCase):
    def test_verified_screens_and_controls(self):
        for name, controls in (
            ("surrender_menu", ["surrender"]),
            ("surrender_confirm", ["cancel", "confirm"]),
        ):
            with self.subTest(name=name):
                image = frame(name)
                self.assertEqual(surrender_screen(image), name)
                self.assertEqual(classify(image)["screen"], name)
                self.assertEqual([c["kind"] for c in observe(image)["controls"]], controls)

    def test_missing_confirmation_anchor_is_unknown(self):
        image = frame("surrender_confirm").copy()
        image[257:284,394:548] = 0
        self.assertIsNone(surrender_screen(image))
        self.assertIsNone(classify(image)["screen"])

    def test_unknown_layout_and_unrelated_screen(self):
        self.assertIsNone(surrender_screen(None))
        self.assertIsNone(surrender_screen(np.zeros((360,772,3), np.uint8)))
        self.assertIsNone(surrender_screen(frame("encounter-friendly20")))
