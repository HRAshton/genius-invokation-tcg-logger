import unittest

from gil_replay.boundaries import BoundaryConfig, BoundaryEvent, MatchBoundaryDetector


class MatchBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.detector = MatchBoundaryDetector(
            BoundaryConfig(enter_score=0.65, exit_score=0.38, enter_ms=1000, exit_ms=4000)
        )

    def test_two_matches_are_split_by_non_tcg_content(self) -> None:
        events = []
        for at_ms, score in [
            (0, 0.9),
            (500, 0.9),
            (1000, 0.9),
            (1500, 0.1),
            (3500, 0.1),
            (5500, 0.1),
            (6000, 0.9),
            (6500, 0.9),
            (7000, 0.9),
        ]:
            events.extend(self.detector.update(at_ms, score))
        self.assertEqual(
            [event.kind for event in events], ["match_started", "match_ended", "match_started"]
        )
        self.assertEqual(events[1].reason, "tcg_field_absent")

    def test_short_detection_drop_does_not_split_match(self) -> None:
        self.detector.update(0, 0.9)
        self.detector.update(1000, 0.9)
        self.assertEqual(self.detector.state, "match")
        self.assertEqual(self.detector.update(1500, 0.1), [])
        self.assertEqual(self.detector.update(2000, 0.9), [])
        self.assertEqual(self.detector.state, "match")

    def test_result_screen_ends_immediately(self) -> None:
        self.detector.update(0, 0.9)
        self.detector.update(1000, 0.9)
        events = self.detector.update(1250, 0.9, explicit_end=True)
        self.assertEqual(events[0].reason, "result_screen")
        self.assertEqual(self.detector.state, "outside")

    def test_finish_resets_active_match(self) -> None:
        self.detector.update(0, 0.9)
        self.detector.update(1000, 0.9)
        self.assertEqual(
            self.detector.finish(1500),
            [BoundaryEvent("match_ended", 1500, "source_ended", 1500)],
        )
        self.assertEqual(self.detector.finish(2000), [])
        self.assertEqual(self.detector.state, "outside")

    def test_legacy_stream_exports_remain_available(self) -> None:
        from gil_replay import stream

        self.assertIs(stream.BoundaryConfig, BoundaryConfig)
        self.assertIs(stream.BoundaryEvent, BoundaryEvent)
        self.assertIs(stream.MatchBoundaryDetector, MatchBoundaryDetector)
