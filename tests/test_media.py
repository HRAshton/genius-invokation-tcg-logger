import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay.media import (
    diagnostic_filter,
    frame_filename,
    parse_fraction,
    sample_times,
    save_array_frame,
)


class MediaTests(unittest.TestCase):
    def test_parse_fraction(self) -> None:
        self.assertAlmostEqual(parse_fraction("11857/200"), 59.285)
        self.assertIsNone(parse_fraction("0/0"))

    def test_sample_times_includes_annotations_and_last_frame(self) -> None:
        values = sample_times(25.0, 10.0, [7.0, 23.0, 99.0])
        self.assertEqual(values, [0.0, 7.0, 10.0, 20.0, 23.0, 24.95])

    def test_invalid_interval_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sample_times(10.0, 0.0)

    def test_redaction_filter_masks_edge_regions(self) -> None:
        value = diagnostic_filter(True)
        self.assertIn("drawbox", value)
        self.assertTrue(value.endswith("scale=960:-2"))
        self.assertEqual(diagnostic_filter(False), "scale=960:-2")

    def test_frame_filename_is_stable(self) -> None:
        self.assertEqual(frame_filename(7.125), "t_000007125.jpg")

    def test_array_frame_redaction_masks_names_and_uid(self) -> None:
        frame = np.full((100, 200, 3), 255, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "frame.jpg"
            save_array_frame(frame, path, redact=True)
            image = np.asarray(Image.open(path))
        self.assertLess(int(image[2, 2].max()), 10)
        self.assertLess(int(image[88, 195].max()), 10)
        self.assertGreater(int(image[50, 100].min()), 240)

    def test_array_redaction_covers_cropped_and_letterboxed_shapes(self) -> None:
        for height, width in ((80, 160), (120, 240), (120, 160)):
            with self.subTest(shape=(height, width)):
                frame = np.full((height, width, 3), 255, dtype=np.uint8)
                with tempfile.TemporaryDirectory() as temporary_directory:
                    path = Path(temporary_directory) / "frame.jpg"
                    save_array_frame(frame, path, redact=True)
                    image = np.asarray(Image.open(path))
                self.assertLess(int(image[1, 1].max()), 10)
                self.assertLess(int(image[round(height * 0.88), width - 2].max()), 10)
                self.assertGreater(int(image[height // 2, width // 2].min()), 240)


if __name__ == "__main__":
    unittest.main()
