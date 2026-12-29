import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay.presence import detect_tcg_presence, normalize_viewport, uses_tall_layout
from gil_replay.vision import TEMPLATE_SPECS, PhaseTemplateDetector


class PresenceTests(unittest.TestCase):
    def test_tall_desktop_layout_is_distinct_from_reference_letterboxing(self) -> None:
        tall = np.full((1040, 1920, 3), 80, dtype=np.uint8)
        tall[:46] = 0
        tall[994:] = 0
        tall[:, 1862:] = 0
        self.assertTrue(uses_tall_layout(tall))

        reference = np.zeros((540, 960, 3), dtype=np.uint8)
        reference[48:492] = 80
        self.assertFalse(uses_tall_layout(reference))

    def test_teal_board_is_found_inside_a_cropped_stream_frame(self) -> None:
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        frame[80:500, 120:850] = (35, 112, 125)
        frame[80:95, 120:850] = (130, 91, 42)
        result = detect_tcg_presence(frame)
        self.assertGreater(result.score, 0.65)
        self.assertIsNotNone(result.viewport)

    def test_letterbox_is_removed_before_phase_detection(self) -> None:
        detector = PhaseTemplateDetector()
        spec = next(item for item in TEMPLATE_SPECS if item.label == "roll_result")
        template = Image.open(
            Path(__file__).parents[1]
            / "src"
            / "gil_replay"
            / "assets"
            / "templates"
            / spec.filename
        ).convert("RGB")
        normalized = np.zeros((444, 960, 3), dtype=np.uint8)
        x1, y1, x2, y2 = spec.bounds
        left, top = round(x1 * 960), round(y1 * 444)
        right, bottom = round(x2 * 960), round(y2 * 444)
        normalized[top:bottom, left:right] = np.asarray(
            template.resize((right - left, bottom - top), Image.Resampling.BILINEAR)
        )
        padded = np.zeros((540, 960, 3), dtype=np.uint8)
        padded[48:492] = normalized
        restored = normalize_viewport(padded, None)
        label, score, _ = detector.detect(restored)
        self.assertEqual(label, "roll_result")
        self.assertGreater(score, 0.99)


if __name__ == "__main__":
    unittest.main()
