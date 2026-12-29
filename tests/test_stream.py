import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from gil_replay.stream import (
    _peak_rss_bytes,
    _safe_source_label,
    run_stream_logger,
)


class StreamBoundaryTests(unittest.TestCase):
    def test_source_label_omits_credentials_and_remote_resource(self) -> None:
        for source, expected in (
            ("rtmp://user:pass@example.invalid/live/private-key?token=secret#fragment",
             "rtmp://example.invalid"),
            ("https://example.invalid:8443/private.m3u8?token=secret",
             "https://example.invalid:8443"),
            ("rtsp://user:pass@[::1]:8554/secret", "rtsp://[::1]:8554"),
            ("rtmp://example.invalid:bad/secret", "remote-source"),
            ("recordings/fixture.mkv", "fixture.mkv"),
        ):
            with self.subTest(source=source):
                self.assertEqual(_safe_source_label(source), expected)

    def test_stream_summary_records_runtime_metrics(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            with patch("gil_replay.stream.iter_stream_frames", return_value=iter(())):
                summary = run_stream_logger(
                    "fixture.mkv",
                    Path(temporary),
                    proof_reports=False,
                )
            self.assertEqual(summary["analyzed_frame_count"], 0)
            self.assertEqual(summary["media_seconds"], 0.0)
            self.assertGreaterEqual(summary["elapsed_seconds"], 0.0)
            self.assertIn("effective_processing_fps", summary)
            self.assertIn("peak_rss_bytes", summary)

    def test_decode_interruption_does_not_create_a_sealed_result(self) -> None:
        def interrupted_frames():
            yield 0, np.zeros((90, 160, 3), dtype=np.uint8)
            raise RuntimeError("decoder interrupted")

        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            output = Path(temporary)
            with (
                patch("gil_replay.stream.iter_stream_frames", return_value=interrupted_frames()),
                self.assertRaisesRegex(RuntimeError, "decoder interrupted"),
            ):
                run_stream_logger("fixture.mkv", output, proof_reports=False)
            self.assertEqual(list(output.glob("*.gil.json")), [])
            self.assertEqual(list(output.glob("*.summary.json")), [])

    @unittest.skipUnless(os.name == "nt", "Windows native RSS regression")
    def test_windows_peak_rss_uses_full_width_process_handle(self) -> None:
        peak_rss = _peak_rss_bytes()
        self.assertIsNotNone(peak_rss)
        self.assertGreater(peak_rss, 0)

    def test_legacy_recorder_export_remains_available(self) -> None:
        from gil_replay.recorder import MatchRecorder
        from gil_replay.stream import MatchRecorder as LegacyRecorder

        self.assertIs(LegacyRecorder, MatchRecorder)
