import unittest

import cv2
import numpy as np

from gil_replay.digit_reader import match_digit, match_digit_variants, read_digits
from gil_replay.phone_enemy import badge_glyph, oceanid_glyphs, oceanid_reference
from gil_replay.visual_preprocessing import FrameFeatures, features, roi_quality


class VisualPrimitiveTests(unittest.TestCase):
    def test_profiles_preserve_source_and_cache_only_per_frame(self):
        frame = np.random.default_rng(2).integers(0, 256, (40, 60, 3), dtype=np.uint8)
        original = frame.copy()
        cache = FrameFeatures(frame)
        self.assertIs(cache.get((3, 4, 20, 15), "number"),
                      cache.get((3, 4, 20, 15), "number"))
        np.testing.assert_array_equal(cache.get((3, 4, 20, 15), "color"), frame[4:19, 3:23])
        self.assertTrue(roi_quality(frame, (-1, 0, 10, 10)).clipped)
        self.assertGreater(roi_quality(frame, (0, 0, 10, 10)).contrast, 0)
        with self.assertRaises(ValueError):
            cache.get((59, 0, 2, 2), "shape")
        np.testing.assert_array_equal(frame, original)
        self.assertEqual(features(frame, "shape").shape, frame.shape[:2])

    def test_unseen_digit_sequences_and_ambiguity(self):
        templates = {}
        for digit in range(10):
            tile = np.zeros((32, 24), dtype=np.uint8)
            cv2.putText(tile, str(digit), (1, 26), cv2.FONT_HERSHEY_SIMPLEX, .9, 255, 2)
            templates[digit] = [features(tile, "number")]
        self.assertEqual(read_digits([templates[n][0] for n in (1, 1, 7)], templates,
                                     min_score=.8, min_margin=.05), 117)
        self.assertIsNone(match_digit(np.zeros((32, 24), np.float32), templates,
                                      min_score=.8, min_margin=.05).digit)
        ambiguous = {1: templates[1], 2: templates[1]}
        self.assertEqual(match_digit(templates[1][0], ambiguous, min_score=.8,
                                     min_margin=.05).reason, "ambiguous")
        self.assertEqual(match_digit_variants([templates[7][0]], templates, min_score=.8,
                                              min_margin=.05).digit, 7)

    def test_reference_badge_preprocessing_matches_previous_transform(self):
        gray = cv2.cvtColor(oceanid_reference(), cv2.COLOR_RGB2GRAY)
        tile = gray[57:74, 348:369]
        detail = tile.astype(np.float32) - cv2.GaussianBlur(tile.astype(np.float32), (5, 5), 1)
        for side, expected in enumerate((detail[3:15, 2:11], detail[3:15, 11:20])):
            np.testing.assert_array_equal(badge_glyph(tile, side), expected)
            old = sorted(((max(float(cv2.matchTemplate(expected, t, cv2.TM_CCOEFF_NORMED)[0, 0])
                               for t in refs), n) for n, refs in oceanid_glyphs().items()),
                         reverse=True)
            result = match_digit(expected, oceanid_glyphs(), min_score=-1, min_margin=0)
            self.assertEqual(result.digit, old[0][1])
            self.assertAlmostEqual(result.score, old[0][0], places=6)
