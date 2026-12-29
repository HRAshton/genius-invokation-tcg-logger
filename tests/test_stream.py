import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from gil_replay.analysis import FrameAnalysis
from gil_replay.boundaries import BoundaryConfig
from gil_replay.journal import recover_journal
from gil_replay.ledger import verify_bundle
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

    def test_synthetic_repeated_matches_recover_all_saved_bundles(self) -> None:
        match_count = 20
        frames_per_cycle = 50
        frame = np.zeros((8, 8, 3), dtype=np.uint8)

        def analyze(at_ms, _frame):
            index = (at_ms // 250) % frames_per_cycle
            return FrameAnalysis(at_ms, {"score": 0.9 if index < 30 else 0.0},
                                 None, 0.0, {})

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                patch("gil_replay.stream.iter_stream_frames",
                      return_value=((i * 250, frame) for i in range(match_count * frames_per_cycle))),
                patch("gil_replay.stream.StreamFrameAnalyzer") as analyzer,
            ):
                analyzer.return_value.analyze.side_effect = analyze
                analyzer.return_value.battle_detector.available = False
                summary = run_stream_logger(
                    "fixture.mkv", root, proof_reports=False,
                    boundary_config=BoundaryConfig(enter_ms=500, exit_ms=500),
                )
            self.assertEqual(summary["analyzed_frame_count"], match_count * frames_per_cycle)
            self.assertEqual(len(summary["matches"]), match_count)
            self.assertEqual(summary["proof_failures"], [])
            report = recover_journal(Path(summary["journal"]))
            self.assertEqual(len(report["matches"]), match_count)
            for saved, recovered in zip(summary["matches"], report["matches"], strict=True):
                bundle = json.loads(Path(saved).read_text(encoding="utf-8"))
                self.assertTrue(verify_bundle(bundle)["valid"])
                self.assertTrue(recovered["publication_recorded"])
                self.assertEqual(recovered["bundle"], bundle)

    def test_decoder_failure_during_active_match_keeps_recoverable_prefix(self) -> None:
        frame = np.zeros((90, 160, 3), dtype=np.uint8)

        def frames():
            for at_ms in (0, 500, 1000):
                yield at_ms, frame
            raise RuntimeError("interrupted active match")

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                patch("gil_replay.stream.iter_stream_frames", return_value=frames()),
                patch("gil_replay.stream.StreamFrameAnalyzer") as analyzer,
                self.assertRaisesRegex(RuntimeError, "interrupted active match"),
            ):
                analyzer.return_value.analyze.side_effect = (
                    lambda at_ms, _frame: FrameAnalysis(at_ms, {"score": 0.9}, None, 0.0, {})
                )
                analyzer.return_value.battle_detector.available = False
                run_stream_logger(
                    "fixture.mkv", root, proof_reports=True,
                    boundary_config=BoundaryConfig(enter_ms=500),
                )
            self.assertEqual(list(root.glob("*.gil.json")), [])
            self.assertEqual(list(root.glob("*.proof")), [])
            self.assertFalse(any(path.is_dir() for path in root.iterdir()))
            report = recover_journal(next(root.glob("*.ndjson")))
            self.assertEqual(len(report["matches"]), 1)
            self.assertFalse(report["matches"][0]["complete"])

    @unittest.skipUnless(os.name == "nt", "Windows native RSS regression")
    def test_windows_peak_rss_uses_full_width_process_handle(self) -> None:
        peak_rss = _peak_rss_bytes()
        self.assertIsNotNone(peak_rss)
        self.assertGreater(peak_rss, 0)

    def test_legacy_recorder_export_remains_available(self) -> None:
        from gil_replay.recorder import MatchRecorder
        from gil_replay.stream import MatchRecorder as LegacyRecorder

        self.assertIs(LegacyRecorder, MatchRecorder)
