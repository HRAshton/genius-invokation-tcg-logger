import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay.numeric_validation import FIXTURES, PROFILES, compare_numeric, render_profile
from gil_replay.presence import active_content_bounds, uses_tall_layout

ROOT = Path(__file__).parent / "fixtures"


class NumericValidationTests(unittest.TestCase):
    def test_missing_wrong_zero_and_unlabelled_are_distinct(self):
        result = compare_numeric({"hp.0": 0, "hp.1": 8, "hp.2": 5},
                                 {"hp.0": 0, "hp.2": 4, "energy.0": 2})
        self.assertEqual(result["counts"], {"correct": 1, "wrong": 1, "missing": 1})
        self.assertIsNone(result["fields"]["hp.1"]["observed"])
        self.assertEqual(result["unlabelled"], {"energy.0": 2})

    def test_reference_profiles_preserve_aspect_without_claiming_tall_geometry(self):
        # Constant nonblack source makes the exact letterbox boundaries known.
        source = np.full((360, 772, 3), 100, dtype=np.uint8)
        for profile in PROFILES:
            with self.subTest(profile=profile):
                frame = render_profile(source, profile)
                bounds = active_content_bounds(frame)
                self.assertIsNotNone(bounds)
                x0, y0, x1, y1 = bounds
                self.assertAlmostEqual((x1-x0)/(y1-y0), 772/360, delta=.01)
                self.assertFalse(uses_tall_layout(frame, content_bounds=bounds))
                if profile.endswith("letterbox"):
                    self.assertEqual(frame.shape[1] * 9, frame.shape[0] * 16)
        with self.assertRaises(ValueError):
            render_profile(source, "unsupported")

    def test_fixture_annotations_refer_to_existing_en_ru_reference_images(self):
        self.assertEqual({fixture.locale for fixture in FIXTURES}, {"en", "ru"})
        for fixture in FIXTURES:
            with self.subTest(fixture=fixture.path), Image.open(ROOT / fixture.path) as image:
                self.assertEqual(image.size, (772, 360))
                self.assertTrue(fixture.expected)
                self.assertTrue(all(type(value) is int and value >= 0
                                    for value in fixture.expected.values()))
