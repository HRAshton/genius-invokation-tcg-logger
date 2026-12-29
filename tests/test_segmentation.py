import unittest

import numpy as np

from gil_replay.analysis import FrameAnalysis
from gil_replay.segmentation import CardPresentationSegmenter, ElementalTuningSegmenter, PhaseSegmenter


class PhaseSegmenterTests(unittest.TestCase):
    def test_segment_is_emitted_after_detection_gap(self) -> None:
        segmenter = PhaseSegmenter(max_gap_ms=500)
        base = {"presence": {"score": 1.0}, "details": {}}
        self.assertEqual(
            segmenter.push(FrameAnalysis(0, phase="action_phase", phase_score=0.9, **base)), []
        )
        self.assertEqual(
            segmenter.push(FrameAnalysis(250, phase="action_phase", phase_score=0.91, **base)), []
        )
        result = segmenter.push(FrameAnalysis(1000, phase=None, phase_score=0.0, **base))
        self.assertEqual(result[0]["label"], "action_phase")
        self.assertEqual(result[0]["samples"], 2)

    def test_only_best_phase_frame_is_retained_in_memory(self) -> None:
        segmenter = PhaseSegmenter(max_gap_ms=500)
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        for index in range(20):
            analysis = FrameAnalysis(
                at_ms=index * 100,
                presence={"score": 1.0},
                phase="starting_hand",
                phase_score=0.8 + index / 1000,
                details={"selected_positions": list(range(index % 5))},
            )
            segmenter.push(analysis, frame)
            self.assertLessEqual(
                sum("_proof_frame" in item for item in segmenter._items),
                1,
            )

    def test_legacy_stream_exports_remain_available(self) -> None:
        from gil_replay import stream

        self.assertIs(stream.PhaseSegmenter, PhaseSegmenter)
        self.assertIs(stream.CardPresentationSegmenter, CardPresentationSegmenter)
        self.assertIs(stream.ElementalTuningSegmenter, ElementalTuningSegmenter)
