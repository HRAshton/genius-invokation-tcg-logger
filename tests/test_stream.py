import io
import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from gil_replay.catalog import CardCatalog
from gil_replay.stream import (
    BoundaryConfig,
    BoundaryEvent,
    FrameAnalysis,
    MatchBoundaryDetector,
    MatchRecorder,
    PhaseSegmenter,
    StreamFrameAnalyzer,
    _peak_rss_bytes,
    _safe_source_label,
    _windows_desktop_capture_source,
    iter_stream_frames,
    run_stream_logger,
)


class StreamBoundaryTests(unittest.TestCase):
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

    def test_windows_desktop_capture_aliases_are_explicit(self) -> None:
        with patch("gil_replay.stream.os.name", "nt"):
            self.assertEqual(_windows_desktop_capture_source("desktop"), "desktop")
            self.assertEqual(_windows_desktop_capture_source("SCREEN:1"), "desktop")
            self.assertIsNone(_windows_desktop_capture_source("recording.mp4"))
        with patch("gil_replay.stream.os.name", "posix"):
            self.assertIsNone(_windows_desktop_capture_source("desktop"))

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

    def test_decoder_reports_nonzero_exit_on_eof(self) -> None:
        process = Mock(stdout=io.BytesIO())
        process.wait.return_value = 1
        with (
            patch("gil_replay.stream.subprocess.Popen", return_value=process),
            self.assertRaisesRegex(RuntimeError, "status 1"),
        ):
            list(iter_stream_frames("fixture.mkv", width=1, height=1))
        process.wait.assert_called_once_with(timeout=5)
        process.terminate.assert_not_called()

    def test_decoder_close_terminates_and_escalates(self) -> None:
        process = Mock(stdout=io.BytesIO(b"abc"))
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("ffmpeg", 5), -9]
        with patch("gil_replay.stream.subprocess.Popen", return_value=process):
            frames = iter_stream_frames("fixture.mkv", width=1, height=1)
            next(frames)
            frames.close()
        self.assertTrue(process.stdout.closed)
        process.terminate.assert_called_once()
        process.kill.assert_called_once()

    def test_incomplete_frame_preserves_original_error(self) -> None:
        process = Mock(stdout=io.BytesIO(b"ab"))
        process.poll.return_value = 1
        process.wait.return_value = 1
        with (
            patch("gil_replay.stream.subprocess.Popen", return_value=process),
            self.assertRaisesRegex(RuntimeError, "Incomplete frame"),
        ):
            list(iter_stream_frames("fixture.mkv", width=1, height=1))

    def test_invalid_decoder_arguments_do_not_start_process(self) -> None:
        with patch("gil_replay.stream.subprocess.Popen") as popen:
            for fps in (0, -1, float("nan"), float("inf")):
                with self.subTest(fps=fps), self.assertRaises(ValueError):
                    list(iter_stream_frames("fixture.mkv", fps=fps))
            popen.assert_not_called()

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

    def test_result_screen_ends_immediately(self) -> None:
        self.detector.update(0, 0.9)
        self.detector.update(1000, 0.9)
        events = self.detector.update(1250, 0.9, explicit_end=True)
        self.assertEqual(events[0].reason, "result_screen")
        self.assertEqual(self.detector.state, "outside")

    def test_analyzer_does_not_infer_hand_without_confirmed_fan_geometry(self) -> None:
        analyzer = StreamFrameAnalyzer()
        frame = np.asarray(
            Image.open(Path(__file__).parent / "fixtures" / "action_phase_5.jpg").convert("RGB")
        )
        with (
            patch("gil_replay.stream.detect_action_hand_count", return_value=None) as detector,
            patch("gil_replay.stream.observe_action_hand") as observer,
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
        with patch("gil_replay.stream.observe_character_roster", return_value=[]) as observer:
            for at_ms in (0, 1999, 2000):
                analyzer.analyze(at_ms, frame)
        self.assertEqual(observer.call_count, 2)

    def test_reference_layout_does_not_use_localized_phase_fallback(self) -> None:
        analyzer = StreamFrameAnalyzer()
        frame = np.asarray(
            Image.open(Path(__file__).parent / "fixtures" / "action_phase_5.jpg").convert("RGB")
        )
        with (
            patch("gil_replay.stream.uses_tall_layout", return_value=False),
            patch("gil_replay.stream.detect_language_neutral_phase") as fallback,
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
            patch("gil_replay.stream.uses_tall_layout", return_value=True),
            patch(
                "gil_replay.stream.detect_language_neutral_phase",
                side_effect=[(None, 0.0), ("localized_phase_banner", 0.79)],
            ),
            patch("gil_replay.stream.observe_character_roster", return_value=[]) as observer,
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
            patch("gil_replay.stream.uses_tall_layout", return_value=True),
            patch("gil_replay.stream.detect_action_hand_count") as hand_count,
            patch("gil_replay.stream.observe_character_roster", return_value=[]),
        ):
            result = analyzer.analyze(0, frame)
        hand_count.assert_not_called()
        self.assertIsNone(result.action_hand)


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


def phase_segment(
    label: str, at_ms: int, *, selected: list[int] | None = None, faces: list[str] | None = None
) -> dict:
    details = {}
    if selected is not None:
        details["selected_positions"] = selected
    if faces is not None:
        details["faces"] = faces
        details["face_confidences"] = [0.9] * len(faces)
    return {
        "label": label,
        "at_ms": at_ms,
        "start_ms": at_ms,
        "end_ms": at_ms + 250,
        "samples": 2,
        "score": 0.95,
        "details": details,
    }


class MatchContextTests(unittest.TestCase):
    def test_failed_atomic_publish_preserves_existing_log(self) -> None:
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="atomic",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            destination = directory / f"{recorder.match_id}.gil.json"
            destination.write_bytes(b"previous log")
            with (
                patch("gil_replay.atomic_files.Path.replace", side_effect=OSError("publish failed")),
                self.assertRaisesRegex(OSError, "publish failed"),
            ):
                recorder.end(BoundaryEvent("match_ended", 1000, "source_ended", 1000))
            self.assertEqual(destination.read_bytes(), b"previous log")
            self.assertEqual(list(directory.glob(".*.tmp")), [])
            journal = recorder.journal_path.read_text(encoding="utf-8")
            self.assertNotIn('"record":"match_saved"', journal)

    def test_card_resolution_followup_is_not_a_second_card_action(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="cards",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            base = {
                "actor_side": "player",
                "stage": "artwork",
                "score": 0.9,
                "region": [0.07, 0.12, 0.22, 0.77],
                "visual_hash": "0123456789abcdef",
                "candidates": [],
                "start_ms": 1000,
                "end_ms": 1250,
                "samples": 2,
            }
            recorder.record_card_presentation({**base, "at_ms": 1000})
            recorder.record_card_presentation({**base, "at_ms": 3500})
            categories = [
                event["payload"].get("category")
                for event in recorder.writer.events
                if event["kind"] == "observation_unresolved"
            ]
            self.assertEqual(categories, ["card_action", "card_effect_followup"])

    def test_same_resolved_card_is_followup_across_four_second_animation(self) -> None:
        manifest = {
            "schema_version": 2,
            "catalog_id": "test-catalog",
            "game_version": "7.0.0",
            "revision": "abc123",
            "source": {},
            "cards": [
                {
                    "id": "a",
                    "names": {"en": "A"},
                    "card_type": "event",
                    "card_subtypes": [],
                    "cost": {"unaligned": 1},
                }
            ],
        }
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            catalog_path = directory / "catalog.json"
            catalog_path.write_text(json.dumps(manifest), encoding="utf-8")
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="cards-long-followup",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
                catalog=CardCatalog.load(catalog_path),
            )
            base = {
                "actor_side": "opponent",
                "stage": "artwork",
                "score": 0.9,
                "region": [0.7, 0.1, 0.8, 0.6],
                "candidates": [],
                "start_ms": 1000,
                "end_ms": 1250,
                "samples": 2,
                "match": {"entity_id": "a", "confidence": 0.9},
            }
            recorder.record_card_presentation(
                {**base, "at_ms": 1000, "visual_hash": "0123456789abcdef"}
            )
            recorder.record_card_presentation(
                {**base, "at_ms": 5000, "visual_hash": "0123456789abcdee"}
            )
            self.assertEqual(
                len([event for event in recorder.writer.events if event["kind"] == "card_played"]),
                1,
            )
            followups = [
                event
                for event in recorder.writer.events
                if event["kind"] == "observation_unresolved"
                and event["payload"].get("category") == "card_effect_followup"
            ]
            self.assertEqual(len(followups), 1)

    def test_localized_end_banner_and_roll_start_a_new_round(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="localized-rounds",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            recorder.record_segment(phase_segment("reroll", 1000, faces=["pyro"] * 8))
            recorder.record_segment(phase_segment("roll_result", 1500, faces=["omni"] * 8))
            recorder.record_segment(phase_segment("localized_phase_banner", 2000))
            recorder.record_segment(phase_segment("localized_phase_banner", 9000))
            recorder.record_segment(phase_segment("roll_result", 11_500, faces=["geo"] * 8))
            recorder.record_segment(phase_segment("reroll", 12_000, faces=["geo"] * 8))
            recorder.record_segment(phase_segment("roll_result", 12_500, faces=["electro"] * 8))

            rounds = [event for event in recorder.writer.events if event["kind"] == "round_started"]
            self.assertEqual([event["payload"]["round"] for event in rounds], [1, 2])
            phases = [
                event["payload"]["phase"]
                for event in recorder.writer.events
                if event["kind"] == "phase_changed"
            ]
            self.assertEqual(phases, ["action", "end"])
            rerolls = [
                event for event in recorder.writer.events if event["kind"] == "dice_reroll_selected"
            ]
            self.assertEqual(
                [event["payload"]["context"] for event in rerolls], ["round_start"] * 2
            )

    def test_localized_banner_during_end_waits_for_roll_screen(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="localized-end",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            recorder.record_segment(phase_segment("reroll", 1000, faces=["pyro"] * 8))
            recorder.record_segment(phase_segment("roll_result", 1500, faces=["omni"] * 8))
            recorder.record_segment(phase_segment("action_phase", 2000))
            recorder.record_segment(phase_segment("end_phase", 9000))
            recorder.record_segment(phase_segment("localized_phase_banner", 11_000))
            self.assertEqual(recorder.semantic_phase, "end")
            recorder.record_segment(phase_segment("reroll", 12_000, faces=["geo"] * 8))
            recorder.record_segment(phase_segment("roll_result", 12_500, faces=["geo"] * 8))
            rounds = [event for event in recorder.writer.events if event["kind"] == "round_started"]
            self.assertEqual([event["payload"]["round"] for event in rounds], [1, 2])

    def test_repeated_roll_result_before_action_is_observation_only(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="repeated-roll-result",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            recorder.record_segment(phase_segment("reroll", 1000, faces=["pyro"] * 8))
            recorder.record_segment(phase_segment("roll_result", 1500, faces=["omni"] * 8))
            recorder.record_segment(phase_segment("roll_result", 2500, faces=["omni"] * 8))
            pools = [event for event in recorder.writer.events if event["kind"] == "dice_pool_set"]
            self.assertEqual(len(pools), 1)

    def test_field_dice_snapshots_are_debounced_and_log_deltas(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="dice",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            first = {
                "faces": ["omni", "electro"],
                "counts": {"electro": 1, "omni": 1},
                "face_confidences": [0.9, 0.9],
                "slot_measurements": [],
                "region": [0.9, 0.2, 0.95, 0.6],
            }
            for at_ms in (100, 350, 600, 850, 2000):
                recorder.record_field_dice(at_ms, first)
            second = {**first, "faces": ["omni"], "counts": {"omni": 1}}
            for at_ms in (2300, 2550, 2800, 3050):
                recorder.record_field_dice(at_ms, second)
            events = [
                event for event in recorder.writer.events if event["kind"] == "dice_pool_observed"
            ]
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0]["payload"]["counts"], {"electro": 1, "omni": 1})
            self.assertEqual(events[1]["payload"]["delta"]["removed"], {"electro": 1})
            observations = [
                item for item in recorder.writer.observations if item["kind"] == "field_dice_pool"
            ]
            self.assertEqual(len(observations), 2)

    def test_action_effect_rerolls_do_not_start_new_rounds(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="test",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            recorder.record_segment(phase_segment("starting_hand", 100, selected=[2, 4]))
            recorder.record_segment(phase_segment("starting_hand", 300, selected=[2, 3, 4]))
            recorder.record_segment(phase_segment("reroll", 1000, selected=[1], faces=["pyro"] * 8))
            recorder.record_segment(phase_segment("roll_result", 1500, faces=["omni"] * 8))
            recorder.record_segment(phase_segment("action_phase", 2000))
            recorder.record_segment(
                phase_segment("reroll", 2500, selected=[2, 3], faces=["hydro"] * 8)
            )
            recorder.record_segment(phase_segment("reroll", 3000, selected=[4], faces=["cryo"] * 8))
            recorder.record_segment(phase_segment("roll_result", 3500, faces=["geo"] * 8))
            recorder.record_segment(phase_segment("end_phase", 4000))
            recorder.record_segment(
                phase_segment("reroll", 5000, selected=[0], faces=["dendro"] * 8)
            )
            recorder.record_segment(phase_segment("roll_result", 5500, faces=["electro"] * 8))
            recorder.end(BoundaryEvent("match_ended", 6000, "source_ended", 6000))

            rounds = [event for event in recorder.writer.events if event["kind"] == "round_started"]
            self.assertEqual([event["payload"]["round"] for event in rounds], [1, 2])
            mulligans = [
                event for event in recorder.writer.events if event["kind"] == "mulligan_selected"
            ]
            self.assertEqual(len(mulligans), 1)
            self.assertEqual(mulligans[0]["payload"]["positions"], [2, 3, 4])
            rerolls = [
                event for event in recorder.writer.events if event["kind"] == "dice_reroll_selected"
            ]
            self.assertEqual(
                [event["payload"]["context"] for event in rerolls],
                ["round_start", "action_effect", "action_effect", "round_start"],
            )

    def test_starting_hand_snapshot_is_private_and_replayable(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="hand",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            segment = phase_segment("starting_hand", 100, selected=[1])
            segment["details"]["hand_cards"] = [
                {"slot": 0, "visual_hash": "0123456789abcdef", "candidates": []}
            ]
            recorder.record_segment(segment)
            recorder.record_segment(phase_segment("reroll", 1000, faces=["pyro"] * 8))
            snapshots = [
                event for event in recorder.writer.events if event["kind"] == "hand_snapshot"
            ]
            self.assertEqual(len(snapshots), 1)
            self.assertEqual(snapshots[0]["visibility"], "private")
            self.assertEqual(
                recorder.writer.state["players"]["player"]["visible_hand"][0]["slot"], 0
            )

    def test_starting_hand_records_initial_and_final_snapshots(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="hand-stages",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            segment = phase_segment("starting_hand", 200, selected=[1])
            segment["details"].update(
                {
                    "initial_hand_cards": [{"slot": 0, "visual_hash": "initial"}],
                    "initial_hand_at_ms": 100,
                    "final_hand_cards": [{"slot": 0, "visual_hash": "final"}],
                    "final_hand_at_ms": 300,
                }
            )
            recorder.record_segment(segment)
            recorder.record_segment(phase_segment("reroll", 1000, faces=["pyro"] * 8))
            snapshots = [
                event for event in recorder.writer.events if event["kind"] == "hand_snapshot"
            ]
            self.assertEqual(
                [event["payload"]["stage"] for event in snapshots],
                ["initial_hand", "final_starting_hand"],
            )
            self.assertEqual([event["at_ms"] for event in snapshots], [100, 300])
            self.assertEqual(
                recorder.writer.state["players"]["player"]["visible_hand"][0]["visual_hash"],
                "final",
            )

    def test_character_identity_requires_temporal_consensus_and_then_freezes(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="roster",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )

            def observation(name: str, entity_id: str) -> list[dict]:
                return [
                    {
                        "actor_side": "player",
                        "slot": 0,
                        "visual_hash": "0123456789abcdef",
                        "candidates": [
                            {
                                "entity_id": entity_id,
                                "entity_kind": "character",
                                "name_en": name,
                                "confidence": 0.9,
                                "consensus_score": 0.5,
                            }
                        ],
                    }
                ]

            recorder.record_character_roster(0, observation("Wrong", "1"))
            recorder.record_character_roster(10000, observation("Collei", "1701"))
            recorder.record_character_roster(20000, observation("Collei", "1701"))
            recorder.record_character_roster(30000, observation("Wrong", "1"))
            identified = [
                event for event in recorder.writer.events if event["kind"] == "character_identified"
            ]
            self.assertEqual(len(identified), 1)
            self.assertEqual(identified[0]["payload"]["name_en"], "Collei")
            self.assertEqual(
                identified[0]["payload"]["resolution"],
                "temporal_multiview_consensus",
            )

    def test_weak_early_votes_can_be_corrected_by_stronger_consensus(self) -> None:
        """Regression test for 5.mkv: weak early votes must not permanently freeze identity."""
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="roster-correction",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )

            def observation(
                name: str,
                entity_id: str,
                confidence: float,
                consensus_score: float,
            ) -> list[dict]:
                return [
                    {
                        "actor_side": "player",
                        "slot": 2,
                        "visual_hash": "0123456789abcdef",
                        "candidates": [
                            {
                                "entity_id": entity_id,
                                "entity_kind": "character",
                                "name_en": name,
                                "confidence": confidence,
                                "consensus_score": consensus_score,
                            }
                        ],
                    }
                ]

            recorder.record_character_roster(52000, observation("Xinyan", "1", 0.7787, 0.259))
            recorder.record_character_roster(62000, observation("Xinyan", "1", 0.7791, 0.258))
            recorder.record_character_roster(
                72000,
                observation("Jadeplume Terrorshroom", "1703", 0.8085, 0.2681),
            )
            recorder.record_character_roster(
                82000,
                observation("Jadeplume Terrorshroom", "1703", 0.8044, 0.2858),
            )
            recorder.record_character_roster(
                92000,
                observation("Jadeplume Terrorshroom", "1703", 0.7885, 0.3369),
            )

            identified = [
                event for event in recorder.writer.events if event["kind"] == "character_identified"
            ]
            self.assertEqual(len(identified), 1)
            self.assertEqual(
                identified[0]["payload"]["name_en"],
                "Jadeplume Terrorshroom",
            )
            self.assertEqual(identified[0]["payload"]["vote_count"], 3)
            self.assertEqual(identified[0]["payload"]["samples"], 5)
            self.assertEqual(
                identified[0]["payload"]["resolution"],
                "temporal_multiview_consensus",
            )

    def test_strong_established_roster_identity_is_not_replaced_by_noise(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="roster-stable",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )

            def observation(name: str, entity_id: str) -> list[dict]:
                return [
                    {
                        "actor_side": "player",
                        "slot": 2,
                        "visual_hash": "0123456789abcdef",
                        "candidates": [
                            {
                                "entity_id": entity_id,
                                "entity_kind": "character",
                                "name_en": name,
                                "confidence": 0.84,
                                "consensus_score": 0.31,
                            }
                        ],
                    }
                ]

            for at_ms in (10000, 20000, 30000):
                recorder.record_character_roster(at_ms, observation("Correct", "1703"))
            for at_ms in (40000, 50000, 60000, 70000):
                recorder.record_character_roster(at_ms, observation("Noise", "1"))

            identified = [
                event for event in recorder.writer.events if event["kind"] == "character_identified"
            ]
            self.assertEqual([event["payload"]["name_en"] for event in identified], ["Correct"])

    def test_repeated_low_contrast_roster_identity_requires_four_votes(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="roster-low-contrast",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            observation = [
                {
                    "actor_side": "opponent",
                    "slot": 0,
                    "visual_hash": "0123456789abcdef",
                    "candidates": [
                        {
                            "entity_id": "1603",
                            "entity_kind": "character",
                            "name_en": "Arataki Itto",
                            "confidence": 0.78,
                            "consensus_score": 0.15,
                        }
                    ],
                }
            ]
            for at_ms in (0, 10000, 20000):
                recorder.record_character_roster(at_ms, observation)
            self.assertFalse(
                any(event["kind"] == "character_identified" for event in recorder.writer.events)
            )
            recorder.record_character_roster(30000, observation)
            identified = [
                event for event in recorder.writer.events if event["kind"] == "character_identified"
            ]
            self.assertEqual(identified[0]["payload"]["name_en"], "Arataki Itto")
            self.assertEqual(identified[0]["payload"]["vote_count"], 4)

    def test_unanimous_tall_player_roster_promotes_after_three_votes(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="tall-roster",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            observation = [
                {
                    "actor_side": "player",
                    "slot": 1,
                    "layout": "tall",
                    "visual_hash": "0123456789abcdef",
                    "candidates": [
                        {
                            "entity_id": "1401",
                            "entity_kind": "character",
                            "name_en": "Fischl",
                            "confidence": 0.79,
                            "consensus_score": 0.27,
                        }
                    ],
                }
            ]
            for at_ms in (0, 10_000, 20_000):
                recorder.record_character_roster(at_ms, observation)
            identified = [
                event for event in recorder.writer.events if event["kind"] == "character_identified"
            ]
            self.assertEqual([event["payload"]["name_en"] for event in identified], ["Fischl"])

    def test_sustained_player_roster_consensus_resolves_low_contrast_card(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="roster-sustained-low-contrast",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )

            def observation(name: str, entity_id: str) -> list[dict]:
                return [
                    {
                        "actor_side": "player",
                        "slot": 2,
                        "visual_hash": "0123456789abcdef",
                        "candidates": [
                            {
                                "entity_id": entity_id,
                                "entity_kind": "character",
                                "name_en": name,
                                "confidence": 0.78,
                                "consensus_score": 0.22,
                            }
                        ],
                    }
                ]

            sequence = [
                ("Correct", "1703"),
                ("Noise A", "1"),
                ("Correct", "1703"),
                ("Noise B", "2"),
                ("Correct", "1703"),
                ("Correct", "1703"),
                ("Noise A", "1"),
                ("Correct", "1703"),
                ("Noise B", "2"),
                ("Correct", "1703"),
                ("Noise C", "3"),
                ("Correct", "1703"),
                ("Correct", "1703"),
            ]
            for index, (name, entity_id) in enumerate(sequence):
                recorder.record_character_roster(
                    index * 10_000,
                    observation(name, entity_id),
                )

            identified = [
                event for event in recorder.writer.events if event["kind"] == "character_identified"
            ]
            self.assertEqual([event["payload"]["name_en"] for event in identified], ["Correct"])
            self.assertEqual(identified[0]["payload"]["vote_count"], 8)
            self.assertEqual(identified[0]["payload"]["samples"], 13)

    def test_action_hand_snapshot_is_debounced_before_state_changes(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="hand-action",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            cards = [
                {
                    "slot": slot,
                    "visual_hash": f"{slot:016x}",
                    "candidates": [],
                }
                for slot in range(5)
            ]
            recorder.semantic_phase = "action"
            recorder.record_action_hand(1000, cards)
            recorder.record_action_hand(3000, cards)
            recorder.record_action_hand(5000, cards)
            snapshots = [
                event for event in recorder.writer.events if event["kind"] == "hand_snapshot"
            ]
            self.assertEqual(len(snapshots), 1)
            self.assertEqual(snapshots[0]["payload"]["stage"], "action_field")

    def test_global_hand_assignment_prefers_appearance_continuity(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="hand-global",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            recorder.writer.state["players"]["player"]["visible_hand"] = [
                {
                    "slot": 0,
                    "visual_hash": "0000000000000000",
                    "match": {"entity_id": "lotus", "name_en": "Lotus"},
                },
                {
                    "slot": 1,
                    "visual_hash": "ffff0000ffff0000",
                    "match": {"entity_id": "paimon", "name_en": "Paimon"},
                },
            ]
            observed = [
                {
                    "slot": 0,
                    "visual_hash": "ffff0000ffff0000",
                    "candidates": [
                        {
                            "entity_id": "lotus",
                            "entity_kind": "card",
                            "name_en": "Lotus",
                            "distance": 10,
                            "confidence": 0.85,
                        },
                        {
                            "entity_id": "paimon",
                            "entity_kind": "card",
                            "name_en": "Paimon",
                            "distance": 10,
                            "confidence": 0.84,
                        },
                    ],
                }
            ]
            reconciled = recorder._reconcile_action_hand(observed, at_ms=1000)
            self.assertEqual(reconciled[0]["match"]["entity_id"], "paimon")
            self.assertEqual(
                reconciled[0]["match"]["resolution"],
                "global_known_hand_assignment",
            )

    def test_new_action_hand_identity_requires_stable_multiview_margin(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="hand-new",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            recorder.semantic_phase = "action"
            recorder.writer.state["players"]["player"]["hand_count"] = 1
            cards = [
                {
                    "slot": 0,
                    "visual_hash": "1234567890abcdef",
                    "candidates": [
                        {
                            "entity_id": "new-card",
                            "entity_kind": "card",
                            "name_en": "New Card",
                            "distance": 8,
                            "confidence": 0.88,
                            "view_votes": 2,
                        },
                        {
                            "entity_id": "other-card",
                            "entity_kind": "card",
                            "name_en": "Other Card",
                            "distance": 10,
                            "confidence": 0.84,
                            "view_votes": 2,
                        },
                    ],
                }
            ]
            count = {"count": 1, "confidence": 0.96}
            recorder.record_action_hand(1000, cards, count_observation=count)
            recorder.record_action_hand(3000, cards, count_observation=count)
            snapshots = [
                event for event in recorder.writer.events if event["kind"] == "hand_snapshot"
            ]
            self.assertEqual(len(snapshots), 1)
            match = snapshots[0]["payload"]["cards"][0]["match"]
            self.assertEqual(match["entity_id"], "new-card")
            self.assertEqual(match["resolution"], "temporal_multiview_action_consensus")

    def test_action_hand_debounce_uses_geometry_when_candidate_ranks_jitter(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="hand-jitter",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            recorder.semantic_phase = "action"
            recorder.writer.state["players"]["player"]["hand_count"] = 1

            def candidate(entity_id: str, confidence: float) -> dict:
                return {
                    "entity_id": entity_id,
                    "entity_kind": "card",
                    "name_en": entity_id,
                    "distance": 8,
                    "confidence": confidence,
                    "view_votes": 2,
                }

            first = [
                {
                    "slot": 0,
                    "visual_hash": "1234567890abcdef",
                    "candidates": [
                        candidate("transient-a", 0.89),
                        candidate("correct", 0.88),
                        candidate("other", 0.83),
                    ],
                }
            ]
            second = [
                {
                    "slot": 0,
                    "visual_hash": "1234567890abcdee",
                    "candidates": [
                        candidate("correct", 0.89),
                        candidate("transient-b", 0.86),
                        candidate("other", 0.82),
                    ],
                }
            ]
            recorder.record_action_hand(
                1000,
                first,
                count_observation={"count": 1, "confidence": 0.96, "edge_positions": [0.4, 0.5]},
            )
            recorder.record_action_hand(
                2000,
                second,
                count_observation={
                    "count": 1,
                    "confidence": 0.96,
                    "edge_positions": [0.405, 0.505],
                },
            )

            snapshots = [
                event for event in recorder.writer.events if event["kind"] == "hand_snapshot"
            ]
            self.assertEqual(len(snapshots), 1)
            self.assertEqual(
                snapshots[0]["payload"]["cards"][0]["match"]["entity_id"],
                "correct",
            )

    def test_action_hand_debounce_rejects_incompatible_geometry(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="hand-geometry",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            recorder.semantic_phase = "action"
            cards = [{"slot": 0, "visual_hash": "0" * 16, "candidates": []}]
            recorder.record_action_hand(
                1000,
                cards,
                count_observation={"count": 1, "confidence": 0.96, "edge_positions": [0.4, 0.5]},
            )
            recorder.record_action_hand(
                2000,
                cards,
                count_observation={"count": 1, "confidence": 0.96, "edge_positions": [0.5, 0.6]},
            )
            self.assertFalse(
                any(event["kind"] == "hand_snapshot" for event in recorder.writer.events)
            )

    def test_implausible_hand_transition_does_not_assert_candidate_identity(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="hand-rejected-identity",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
                proof_report=True,
            )
            recorder.semantic_phase = "action"
            recorder.writer.state["players"]["player"]["hand_count"] = 1
            frame = np.full((90, 160, 3), 127, dtype=np.uint8)
            cards = [
                {
                    "slot": slot,
                    "visual_hash": f"{slot:016x}",
                    "candidates": [
                        {
                            "entity_id": f"card-{slot}",
                            "entity_kind": "card",
                            "name_en": f"Card {slot}",
                            "distance": 4,
                            "confidence": 0.9,
                            "view_votes": 2,
                        },
                        {
                            "entity_id": f"other-{slot}",
                            "entity_kind": "card",
                            "name_en": f"Other {slot}",
                            "distance": 8,
                            "confidence": 0.82,
                            "view_votes": 2,
                        },
                    ],
                }
                for slot in range(4)
            ]
            count = {
                "count": 4,
                "confidence": 0.96,
                "edge_positions": [0.3, 0.4, 0.5, 0.6, 0.7],
            }
            recorder.record_action_hand(1000, cards, frame, count_observation=count)
            recorder.record_action_hand(2000, cards, frame, count_observation=count)

            observation = next(
                item for item in recorder.writer.observations if item["kind"] == "action_hand"
            )
            self.assertTrue(all("match" not in card for card in observation["value"]["cards"]))
            self.assertFalse(
                any(event["kind"] == "hand_snapshot" for event in recorder.writer.events)
            )
            self.assertIn(2000, recorder._proof_frames)
            recorder._proof_temporary.cleanup()

    def test_repeated_weak_new_identity_is_not_copied_across_slots(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="hand-collision",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            cards = []
            for slot in range(3):
                cards.append(
                    {
                        "slot": slot,
                        "visual_hash": f"{slot:016x}",
                        "candidates": [
                            {
                                "entity_id": "same-card",
                                "entity_kind": "card",
                                "name_en": "Same Card",
                                "distance": 8,
                                "confidence": 0.84,
                                "view_votes": 2,
                            },
                            {
                                "entity_id": f"other-{slot}",
                                "entity_kind": "card",
                                "name_en": "Other Card",
                                "distance": 10,
                                "confidence": 0.82,
                                "view_votes": 2,
                            },
                        ],
                    }
                )
            resolved = recorder._resolve_new_action_identities(cards, samples=2)
            self.assertTrue(all("match" not in card for card in resolved))

    def test_action_hand_lifecycle_draw_reorder_and_unexplained_removal(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="hand-lifecycle",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            recorder.semantic_phase = "action"
            player = recorder.writer.state["players"]["player"]
            player["hand_count"] = 3
            player["visible_hand"] = [
                {"slot": 0, "visual_hash": "0" * 16, "match": {"entity_id": "a", "name_en": "A"}},
                {"slot": 1, "visual_hash": "f" * 16, "match": {"entity_id": "b", "name_en": "B"}},
            ]
            recorder._append(
                at_ms=500,
                kind="card_tuned",
                actor="player",
                payload={"count": 1, "identity_status": "unresolved"},
                visibility="private",
            )

            def candidate(entity_id: str, confidence: float = 0.9) -> dict:
                return {
                    "entity_id": entity_id,
                    "entity_kind": "card",
                    "name_en": entity_id.upper(),
                    "distance": 6,
                    "confidence": confidence,
                    "view_votes": 2,
                }

            def observe(at_ms: int, ids: list[str]) -> None:
                cards = [
                    {
                        "slot": slot,
                        "visual_hash": ("f" * 16 if entity_id == "b" else f"{slot:016x}"),
                        "candidates": [candidate(entity_id), candidate(f"other-{slot}", 0.84)],
                    }
                    for slot, entity_id in enumerate(ids)
                ]
                positions = [0.35 + 0.08 * index for index in range(len(ids) + 1)]
                recorder.record_action_hand(
                    at_ms,
                    cards,
                    count_observation={
                        "count": len(ids),
                        "confidence": 0.96,
                        "edge_positions": positions,
                    },
                )

            observe(1000, ["b", "a"])
            observe(2000, ["b", "a"])
            observe(4000, ["b", "a", "c"])
            observe(5000, ["b", "a", "c"])
            observe(7000, ["a", "c"])
            observe(8000, ["a", "c"])

            draws = [event for event in recorder.writer.events if event["kind"] == "cards_drawn"]
            self.assertEqual([event["payload"]["count"] for event in draws], [1])
            removals = [
                event
                for event in recorder.writer.events
                if event["kind"] == "observation_unresolved"
                and event["payload"].get("category") == "hand_count_decrease"
            ]
            self.assertEqual(len(removals), 1)
            self.assertFalse(
                any(event["kind"] == "card_discarded" for event in recorder.writer.events)
            )
            snapshots = [
                event for event in recorder.writer.events if event["kind"] == "hand_snapshot"
            ]
            self.assertEqual(
                [event["payload"]["observed_count"] for event in snapshots],
                [2, 3, 2],
            )

    def test_unchanged_hand_count_preserves_known_identity_multiset(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="hand-identity-regression",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            recorder.semantic_phase = "action"
            player = recorder.writer.state["players"]["player"]
            player["hand_count"] = 3
            player["visible_hand"] = [
                {"slot": 0, "match": {"entity_id": "a", "name_en": "A"}},
                {"slot": 1, "match": {"entity_id": "b", "name_en": "B"}},
            ]
            recorder._append(
                at_ms=500,
                kind="card_tuned",
                actor="player",
                payload={"count": 1, "identity_status": "unresolved"},
                visibility="private",
            )
            cards = [
                {
                    "slot": slot,
                    "visual_hash": f"{slot:016x}",
                    "candidates": [
                        {
                            "entity_id": entity_id,
                            "entity_kind": "card",
                            "name_en": entity_id.upper(),
                            "distance": 4,
                            "confidence": 0.9,
                            "view_votes": 2,
                        },
                        {
                            "entity_id": f"other-{slot}",
                            "entity_kind": "card",
                            "name_en": "Other",
                            "distance": 8,
                            "confidence": 0.82,
                            "view_votes": 2,
                        },
                    ],
                }
                for slot, entity_id in enumerate(("c", "d"))
            ]
            geometry = {
                "count": 2,
                "confidence": 0.96,
                "edge_positions": [0.4, 0.5, 0.6],
            }
            recorder.record_action_hand(1000, cards, count_observation=geometry)
            recorder.record_action_hand(2000, cards, count_observation=geometry)

            snapshots = [
                event for event in recorder.writer.events if event["kind"] == "hand_snapshot"
            ]
            self.assertEqual(len(snapshots), 1)
            matches = [card["match"] for card in snapshots[0]["payload"]["cards"]]
            self.assertEqual(
                sorted(match["entity_id"] for match in matches),
                ["a", "b"],
            )
            self.assertTrue(
                all(match["resolution"] == "stable_hand_state_continuity" for match in matches)
            )

            recorder._append(
                at_ms=2500,
                kind="cards_drawn",
                actor="player",
                payload={"count": 1, "source": "test"},
                visibility="private",
            )
            after_draw = recorder._reconcile_action_hand(cards, at_ms=3000)
            self.assertTrue(all("match" not in card for card in after_draw))

    def test_round_one_hand_increase_requires_confirmed_local_card_action(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="hand-round-one-increase",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            recorder.semantic_phase = "action"
            player = recorder.writer.state["players"]["player"]
            player["visible_hand"] = [
                {"slot": slot, "match": {"entity_id": entity_id, "name_en": entity_id.upper()}}
                for slot, entity_id in enumerate(("a", "b", "c", "d", "e"))
            ]
            cards = [
                {
                    "slot": slot,
                    "visual_hash": f"{slot:016x}",
                    "candidates": [
                        {
                            "entity_id": entity_id,
                            "entity_kind": "card",
                            "name_en": entity_id.upper(),
                            "distance": 4,
                            "confidence": 0.92,
                            "view_votes": 2,
                        },
                        {
                            "entity_id": f"other-{slot}",
                            "entity_kind": "card",
                            "name_en": "Other",
                            "distance": 8,
                            "confidence": 0.82,
                            "view_votes": 2,
                        },
                    ],
                }
                for slot, entity_id in enumerate(("a", "b", "c", "d", "e", "false-draw"))
            ]
            geometry = {
                "count": 6,
                "confidence": 0.96,
                "edge_positions": [0.30, 0.38, 0.46, 0.54, 0.62, 0.70, 0.78],
            }
            recorder.record_action_hand(1000, cards, count_observation=geometry)
            recorder.record_action_hand(2000, cards, count_observation=geometry)

            self.assertFalse(
                any(event["kind"] == "cards_drawn" for event in recorder.writer.events)
            )
            self.assertFalse(
                any(event["kind"] == "hand_snapshot" for event in recorder.writer.events)
            )
            rejection = next(
                event
                for event in recorder.writer.events
                if event["kind"] == "observation_unresolved"
                and event["payload"].get("category") == "hand_count_transition"
            )
            self.assertEqual(rejection["payload"]["observed_count"], 6)

    def test_duplicate_action_cards_survive_global_reordering(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="hand-duplicates",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            recorder.writer.state["players"]["player"]["visible_hand"] = [
                {
                    "slot": slot,
                    "visual_hash": f"{slot:016x}",
                    "match": {"entity_id": "a", "name_en": "A"},
                }
                for slot in range(2)
            ]
            observed = [
                {
                    "slot": slot,
                    "visual_hash": f"{1 - slot:016x}",
                    "candidates": [
                        {
                            "entity_id": "a",
                            "entity_kind": "card",
                            "name_en": "A",
                            "distance": 4,
                            "confidence": 0.9,
                        }
                    ],
                }
                for slot in range(2)
            ]
            reconciled = recorder._reconcile_action_hand(observed, at_ms=1000)
            self.assertEqual(
                [card["match"]["entity_id"] for card in reconciled],
                ["a", "a"],
            )

    def test_confirmed_play_and_tuning_remove_only_visible_local_cards(self) -> None:
        manifest = {
            "schema_version": 2,
            "catalog_id": "test-catalog",
            "game_version": "7.0.0",
            "revision": "abc123",
            "source": {},
            "cards": [
                {
                    "id": entity_id,
                    "names": {"en": name},
                    "card_type": "event",
                    "card_subtypes": [],
                    "cost": {"unaligned": 1},
                }
                for entity_id, name in (("a", "A"), ("b", "B"))
            ],
        }
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            catalog_path = directory / "catalog.json"
            catalog_path.write_text(json.dumps(manifest), encoding="utf-8")
            catalog = CardCatalog.load(catalog_path)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="hand-actions",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
                catalog=catalog,
            )
            player = recorder.writer.state["players"]["player"]
            player["hand_count"] = 2
            player["visible_hand"] = [
                {"slot": 0, "match": {"entity_id": "a"}, "candidates": []},
                {"slot": 1, "match": {"entity_id": "b"}, "candidates": []},
            ]
            base = {
                "actor_side": "player",
                "stage": "artwork",
                "score": 0.95,
                "region": [0.07, 0.12, 0.22, 0.77],
                "visual_hash": "0123456789abcdef",
                "candidates": [],
                "start_ms": 1000,
                "end_ms": 1250,
                "samples": 2,
            }
            recorder.record_card_presentation(
                {
                    **base,
                    "at_ms": 1000,
                    "match": {"entity_id": "a", "confidence": 0.95},
                }
            )
            recorder._append(
                at_ms=6500,
                kind="observation_unresolved",
                actor="player",
                payload={
                    "category": "hand_count_decrease",
                    "reason": "card_removal_action_not_observed",
                    "previous_count": 1,
                    "observed_count": 0,
                },
                visibility="private",
            )
            recorder._append(
                at_ms=6500,
                kind="hand_snapshot",
                actor="player",
                payload={"stage": "action_field", "cards": [], "observed_count": 0},
                visibility="private",
            )
            recorder.record_elemental_tuning(
                {
                    **base,
                    "at_ms": 6000,
                    "start_ms": 5500,
                    "end_ms": 6000,
                    "match": {"entity_id": "b", "confidence": 0.95},
                }
            )
            self.assertEqual(
                [
                    event["kind"]
                    for event in recorder.writer.events
                    if event["kind"] in {"card_played", "card_tuned"}
                ],
                ["card_played", "card_tuned"],
            )
            self.assertEqual(
                recorder.writer.state["players"]["player"]["hand_count"],
                0,
            )

    def test_unconfirmed_tuning_preview_does_not_remove_a_card(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="tuning",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            recorder.record_elemental_tuning(
                {
                    "at_ms": 2000,
                    "score": 0.9,
                    "region": [0.8, 0.2, 0.9, 0.7],
                    "visual_hash": "0123456789abcdef",
                    "candidates": [],
                }
            )
            tuned = [event for event in recorder.writer.events if event["kind"] == "card_tuned"]
            self.assertEqual(tuned, [])
            unresolved = [
                event
                for event in recorder.writer.events
                if event["kind"] == "observation_unresolved"
            ]
            self.assertEqual(unresolved[-1]["payload"]["category"], "card_tuning_preview")
            self.assertEqual(unresolved[-1]["payload"]["reason"], "completion_not_confirmed")
            self.assertEqual(recorder.writer.state["players"]["player"]["hand_count"], 5)

    def test_missing_battle_counter_remains_unknown_at_match_end(self) -> None:
        for reason, victory in (("source_ended", False), ("result_screen", True)):
            with self.subTest(reason=reason), TemporaryDirectory() as temporary:
                directory = Path(temporary)
                recorder = MatchRecorder(
                    output_directory=directory,
                    journal_path=directory / "session.ndjson",
                    session_id="unknown-total",
                    match_number=1,
                    observer_id="player",
                    opponent_id="opponent",
                    source="fixture.mkv",
                    fps=4.0,
                    boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
                )
                recorder.end(BoundaryEvent("match_ended", 1000, reason, 1000), victory=victory)
                self.assertIsNone(recorder.writer.state["battle"]["total"])
                self.assertFalse(recorder.writer.state["battle"]["active"])
                self.assertFalse(any(
                    event["kind"] == "battle_counter_observed"
                    for event in recorder.writer.events
                ))
                ended = next(event for event in recorder.writer.events
                             if event["kind"] == "battle_ended")
                self.assertIsNone(ended["payload"]["total"])

    def test_battle_can_advance_during_an_existing_round(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="multi",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            recorder.record_segment(phase_segment("reroll", 1000, selected=[], faces=["pyro"] * 8))
            recorder.record_segment(phase_segment("roll_result", 1500, faces=["omni"] * 8))
            recorder.record_segment(phase_segment("action_phase", 2000))
            counter_1 = {
                "index": 1,
                "total": 2,
                "confidence": 0.88,
                "text": "1/2",
                "method": "image_geometry",
            }
            recorder.record_battle_counter(2100, counter_1)
            recorder.record_battle_counter(4100, counter_1)
            counter_2 = {
                "index": 2,
                "total": 2,
                "confidence": 0.88,
                "text": "2/2",
                "method": "image_geometry",
            }
            recorder.record_battle_counter(6000, counter_2)
            recorder.record_battle_counter(8000, counter_2)
            recorder.record_segment(phase_segment("end_phase", 9000))
            recorder.record_segment(
                phase_segment("reroll", 10000, selected=[], faces=["hydro"] * 8)
            )
            recorder.record_segment(phase_segment("roll_result", 10500, faces=["geo"] * 8))
            recorder.end(BoundaryEvent("match_ended", 11000, "source_ended", 11000))

            starts = [
                event for event in recorder.writer.events if event["kind"] == "battle_started"
            ]
            self.assertEqual([event["payload"]["index"] for event in starts], [1, 2])
            self.assertEqual(starts[1]["payload"]["entered_during_round"], 1)
            rounds = [event for event in recorder.writer.events if event["kind"] == "round_started"]
            self.assertEqual([event["payload"]["battle_index"] for event in rounds], [1, 2])
            self.assertEqual(
                [event["payload"]["round_started_in_battle"] for event in rounds], [1, 1]
            )
            counters = [
                observation
                for observation in recorder.writer.observations
                if observation["kind"] == "battle_counter"
            ]
            self.assertTrue(counters)
            self.assertTrue(
                all(
                    observation["detector"] == "battle-counter-image-geometry-v1"
                    for observation in counters
                )
            )

    def test_new_battle_clears_and_reidentifies_opponent_roster(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            directory = Path(temporary)
            recorder = MatchRecorder(
                output_directory=directory,
                journal_path=directory / "session.ndjson",
                session_id="multi-roster",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )

            def roster(name: str, entity_id: str) -> list[dict]:
                return [
                    {
                        "actor_side": "opponent",
                        "slot": 0,
                        "visual_hash": "0123456789abcdef",
                        "match": {
                            "entity_id": entity_id,
                            "name_en": name,
                            "confidence": 0.95,
                            "catalog_revision": "test",
                        },
                        "candidates": [],
                    }
                ]

            recorder.record_character_roster(1000, roster("Dvalin", "2502"))
            second = {
                "index": 2,
                "total": 2,
                "confidence": 0.9,
                "text": "2/2",
                "method": "image_geometry",
            }
            recorder.record_battle_counter(2000, second)
            recorder.record_battle_counter(3000, second)
            opponent_character = list(
                recorder.writer.state["players"]["opponent"]["characters"].values()
            )[0]
            self.assertNotIn("catalog_id", opponent_character)
            recorder.record_character_roster(
                4000,
                roster("Golden Wolflord", "2501"),
            )

            identified = [
                event for event in recorder.writer.events if event["kind"] == "character_identified"
            ]
            self.assertEqual(
                [event["payload"]["name_en"] for event in identified],
                ["Dvalin", "Golden Wolflord"],
            )
            self.assertEqual(
                [event["payload"]["battle_index"] for event in identified],
                [1, 2],
            )


if __name__ == "__main__":
    unittest.main()
