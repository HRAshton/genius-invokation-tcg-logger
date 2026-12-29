import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from gil_replay.analysis import FrameAnalysis, StreamFrameAnalyzer


class FrameAnalyzerTests(unittest.TestCase):
    def test_analyzer_does_not_infer_hand_without_confirmed_fan_geometry(self) -> None:
        analyzer = StreamFrameAnalyzer()
        frame = np.asarray(
            Image.open(Path(__file__).parent / "fixtures" / "action_phase_5.jpg").convert("RGB")
        )
        with (
            patch("gil_replay.analysis.detect_action_hand_count", return_value=None) as detector,
            patch("gil_replay.analysis.observe_action_hand") as observer,
        ):
            result = analyzer.analyze(0, frame)
        detector.assert_called_once()
        observer.assert_not_called()
        self.assertIsNone(result.action_hand)

    def test_reference_analyzer_retries_roster_between_recorder_samples(self) -> None:
        analyzer = StreamFrameAnalyzer()
        frame = np.asarray(
            Image.open(Path(__file__).parent / "fixtures" / "action_phase_5.jpg").convert("RGB")
        )
        with patch("gil_replay.analysis.observe_character_roster", return_value=[]) as observer:
            for at_ms in (0, 1999, 2000):
                analyzer.analyze(at_ms, frame)
        self.assertEqual(observer.call_count, 2)

    def test_reference_layout_does_not_use_localized_phase_fallback(self) -> None:
        analyzer = StreamFrameAnalyzer()
        frame = np.asarray(
            Image.open(Path(__file__).parent / "fixtures" / "action_phase_5.jpg").convert("RGB")
        )
        with (
            patch("gil_replay.analysis.uses_tall_layout", return_value=False),
            patch("gil_replay.analysis.detect_language_neutral_phase") as fallback,
        ):
            analyzer.analyze(0, frame)
        fallback.assert_not_called()

    def test_tall_roster_waits_for_first_action_banner(self) -> None:
        analyzer = StreamFrameAnalyzer()
        analyzer.phase_detector.detect = unittest.mock.Mock(return_value=(None, 0.0, None))
        analyzer.phase_detector.detect_centered_crop = unittest.mock.Mock(
            return_value=(None, 0.0, None)
        )
        frame = np.asarray(
            Image.open(Path(__file__).parent / "fixtures" / "action_phase_5.jpg").convert("RGB")
        )
        with (
            patch("gil_replay.analysis.uses_tall_layout", return_value=True),
            patch(
                "gil_replay.analysis.detect_language_neutral_phase",
                side_effect=[(None, 0.0), ("localized_phase_banner", 0.79)],
            ),
            patch("gil_replay.analysis.observe_character_roster", return_value=[]) as observer,
        ):
            analyzer.analyze(0, frame)
            analyzer.analyze(250, frame)
        self.assertEqual(observer.call_count, 1)

    def test_tall_layout_does_not_run_reference_hand_detector(self) -> None:
        analyzer = StreamFrameAnalyzer()
        frame = np.asarray(
            Image.open(Path(__file__).parent / "fixtures" / "action_phase_5.jpg").convert("RGB")
        )
        with (
            patch("gil_replay.analysis.uses_tall_layout", return_value=True),
            patch("gil_replay.analysis.detect_action_hand_count") as hand_count,
            patch("gil_replay.analysis.observe_character_roster", return_value=[]),
        ):
            result = analyzer.analyze(0, frame)
        hand_count.assert_not_called()
        self.assertIsNone(result.action_hand)

    def test_legacy_stream_exports_remain_available(self) -> None:
        from gil_replay import stream

        self.assertIs(stream.FrameAnalysis, FrameAnalysis)
        self.assertIs(stream.StreamFrameAnalyzer, StreamFrameAnalyzer)
