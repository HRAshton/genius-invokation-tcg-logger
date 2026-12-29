import unittest

import numpy as np

from gil_replay.analysis import FrameAnalysis
from gil_replay.segmentation import (
    CardPresentationSegmenter,
    ElementalTuningSegmenter,
    PhaseSegmenter,
)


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


class EvidenceRetentionTests(unittest.TestCase):
    def test_starting_hand_retains_only_initial_final_and_best_frames(self) -> None:
        segmenter = PhaseSegmenter()
        for index in range(100):
            frame = np.full((8, 8, 3), index, dtype=np.uint8)
            analysis = FrameAnalysis(
                at_ms=index * 100, presence={}, phase="starting_hand",
                phase_score=0.9, details={"hand_cards": [{"slot": 0}], "selected_positions": []},
            )
            segmenter.push(analysis, frame)
            retained = sum(
                isinstance(value, np.ndarray)
                for item in segmenter._items for value in item.values()
            )
            self.assertLessEqual(retained, 3)
        result = segmenter.flush()[0]
        self.assertEqual(result["samples"], 100)
        self.assertEqual(int(result["_initial_hand_proof_frame"][0, 0, 0]), 0)
        self.assertEqual(int(result["_final_hand_proof_frame"][0, 0, 0]), 99)

    def test_action_segmenters_retain_only_winning_frame(self) -> None:
        for segmenter, field in (
            (CardPresentationSegmenter(), "card_presentation"),
            (ElementalTuningSegmenter(), "elemental_tuning"),
        ):
            with self.subTest(field=field):
                for index in range(100):
                    frame = np.full((8, 8, 3), index, dtype=np.uint8)
                    score = 0.95 if index == 25 else 0.8
                    item = {"stage": "artwork", "score": score, "match": None}
                    analysis = FrameAnalysis(
                        at_ms=index * 100, presence={}, phase=None, phase_score=0,
                        details={}, **{field: item},
                    )
                    segmenter.push(analysis, frame)
                    self.assertLessEqual(
                        sum("_proof_frame" in item for item in segmenter._items), 1,
                    )
                result = segmenter.flush()[0]
                self.assertEqual(result["samples"], 100)
                self.assertEqual(result["at_ms"], 2500)
                self.assertEqual(int(result["_proof_frame"][0, 0, 0]), 25)

    def test_gap_emits_previous_episode_without_losing_new_evidence(self) -> None:
        segmenter = CardPresentationSegmenter()
        for at_ms, pixel in ((0, 10), (1000, 20)):
            result = segmenter.push(
                FrameAnalysis(at_ms, {}, None, 0, {},
                              card_presentation={"stage": "artwork", "score": 0.9}),
                np.full((8, 8, 3), pixel, dtype=np.uint8),
            )
        self.assertEqual(int(result[0]["_proof_frame"][0, 0, 0]), 10)
        self.assertEqual(int(segmenter.flush()[0]["_proof_frame"][0, 0, 0]), 20)


class AdjacentPresentationTests(unittest.TestCase):
    def test_adjacent_confirmed_identities_and_actor_changes_are_separate(self):
        segmenter = CardPresentationSegmenter()
        results = []
        for index, (actor, identity) in enumerate(
            (("player", "a"), ("player", "b"), ("opponent", "b"))
        ):
            results.extend(segmenter.push(FrameAnalysis(
                index * 100, {}, None, 0, {},
                card_presentation={"stage": "artwork", "actor_side": actor,
                                   "score": 0.9, "match": {"entity_id": identity}},
            )))
        results.extend(segmenter.flush())
        self.assertEqual([(item["actor_side"], item["match"]["entity_id"]) for item in results],
                         [("player", "a"), ("player", "b"), ("opponent", "b")])
