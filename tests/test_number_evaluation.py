import unittest

import cv2
import numpy as np

from gil_replay.number_evaluation import evaluate_numbers


class NumberEvaluationTests(unittest.TestCase):
    def test_counts_negatives_and_episode_breakdown(self):
        def glyph(n):
            mask = np.zeros((40, 32), np.uint8)
            cv2.putText(mask, str(n), (5, 32), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
            return mask

        report = evaluate_numbers(
            [("a", glyph(3), 3), ("b", np.zeros((40, 32), np.uint8), None)],
            {n: [glyph(n)] for n in range(10)}, min_score=.8, min_margin=.04)
        self.assertEqual(report["counts"]["correct"], 1)
        self.assertEqual(report["counts"]["negative_rejected"], 1)
        self.assertEqual(report["counts"]["false_positive"], 0)
        self.assertIn("b", report["episodes"])
