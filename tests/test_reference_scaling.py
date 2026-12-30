"""Synthetic resize/letterbox regression on recorded EN and RU source frames."""
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from gil_replay.action_ui import observe_action_controls
from gil_replay.presence import active_content_bounds, normalize_viewport, uses_tall_layout

ROOT = Path(__file__).parent / "fixtures"


class ReferenceScalingTests(unittest.TestCase):
    def test_reference_letterbox_preserves_normalized_observations(self):
        for path in (ROOT / "phone-fischl.png", ROOT / "video_actions/7-before.png"):
            with self.subTest(path=path.name):
                rgb = np.asarray(Image.open(path).convert("RGB"))
                canonical = normalize_viewport(rgb, None)
                # Exact reference-size content in a synthetic 16:9 capture.
                padded = np.pad(canonical, ((48, 48), (0, 0), (0, 0)))
                bounds = active_content_bounds(padded)
                self.assertEqual(bounds, (0, 48, 960, 492))
                self.assertFalse(uses_tall_layout(padded, content_bounds=bounds))
                normalized = normalize_viewport(padded, None, content_bounds=bounds)
                np.testing.assert_array_equal(normalized, canonical)
                first = observe_action_controls(cv2.resize(canonical, (772, 360),
                                                            interpolation=cv2.INTER_AREA))
                second = observe_action_controls(cv2.resize(normalized, (772, 360),
                                                             interpolation=cv2.INTER_AREA))
                self.assertEqual(first, second)

    def test_tall_layout_is_not_equated_to_reference_geometry(self):
        # Geometric negative only, not a real desktop recording.
        tall = np.full((720, 1280, 3), 100, dtype=np.uint8)
        self.assertTrue(uses_tall_layout(tall))
