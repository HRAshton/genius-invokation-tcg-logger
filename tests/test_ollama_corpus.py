import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from gil_replay.ollama_corpus import (
    duration_ms,
    read_window,
    select_videos,
    spread_indices,
    window_starts,
)


class CorpusSamplingTests(unittest.TestCase):
    def test_spread_is_bounded_unique_and_in_order(self):
        self.assertEqual(spread_indices(0, 3), [])
        self.assertEqual(spread_indices(5, 1), [2])
        self.assertEqual(spread_indices(5, 9), list(range(5)))
        self.assertEqual(spread_indices(10, 3), [0, 4, 9])
        with self.assertRaises(ValueError):
            spread_indices(3, 0)

    def test_selects_middle_segment_across_sessions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("a", "b", "c"):
                folder = root / name
                folder.mkdir()
                for segment in ("part-1.mkv", "part-2.mkv", "part-3.mkv"):
                    (folder / segment).touch()
            (root / "empty").mkdir()
            self.assertEqual(select_videos(root, 2), [root / n / "part-2.mkv" for n in ("a", "c")])

    def test_window_starts_respect_short_segments(self):
        self.assertEqual(window_starts(100, 4, 3, 2), [0])
        self.assertEqual(window_starts(11500, 2, 3, 2), [2500, 7500])
        for fps in (0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                window_starts(1000, 1, 1, fps)

    @patch("gil_replay.ollama_corpus.subprocess.run")
    def test_duration_rejects_nonfinite_values(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, b'{"format":{"duration":"NaN"}}')
        with self.assertRaises(ValueError):
            duration_ms(Path("test.mkv"))

    @patch("gil_replay.ollama_corpus.subprocess.run")
    def test_decoded_frames_keep_source_timestamps(self, run):
        size = 640 * 360 * 3
        run.return_value = subprocess.CompletedProcess([], 0, bytes(size * 2))
        frames = read_window(Path("test.mkv"), 12000, 2, 4)
        self.assertEqual([t for t, _ in frames], [12000, 12250])
        self.assertEqual(frames[0][1].shape, (360, 640, 3))
        self.assertEqual(frames[0][1].dtype, np.uint8)
        self.assertIn("-ss", run.call_args.args[0])

    @patch("gil_replay.ollama_corpus.subprocess.run")
    def test_rejects_partial_frames(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, b"partial")
        with self.assertRaises(ValueError):
            read_window(Path("test.mkv"), 0, 1, 2)
