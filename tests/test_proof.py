import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from gil_replay.canonical import proof_seal
from gil_replay.ledger import LedgerWriter
from gil_replay.proof import (
    _render_report,
    build_proof_package,
    file_sha256,
    select_proof_moments,
    verify_proof_package,
)
from gil_replay.stream import BoundaryEvent, MatchRecorder


def _bundle() -> dict:
    writer = LedgerWriter(
        {
            "schema_version": 4,
            "match_id": "<proof-test>",
            "observer_id": "<player>",
            "players": [
                {
                    "id": "<player>",
                    "hand_count": 5,
                    "deck_count": 25,
                    "characters": [{"id": "p1", "max_hp": 10}],
                    "active_character": "p1",
                },
                {
                    "id": "opponent",
                    "hand_count": 5,
                    "deck_count": 25,
                    "characters": [{"id": "o1", "max_hp": 10}],
                    "active_character": "o1",
                },
            ],
            "detector": {"name": "test", "version": "1"},
        }
    )
    evidence = writer.observe(
        at_ms=1250,
        kind="phase_screen",
        value={"phase": "roll"},
        confidence=0.9,
        detector="test",
    )
    writer.append(at_ms=1000, kind="match_started", payload={"reason": "test"})
    writer.append(
        at_ms=1300,
        kind="phase_changed",
        payload={"phase": "roll"},
        confidence=0.9,
        evidence=[evidence],
    )
    writer.append(at_ms=2000, kind="match_ended", payload={"reason": "test"})
    return writer.bundle()


class ProofTests(unittest.TestCase):
    def test_report_has_named_character_and_visible_hand_sections(self) -> None:
        bundle = _bundle()
        player = bundle["final_state"]["players"]["<player>"]
        player["characters"]["p1"]["name_en"] = "Collei"
        player["visible_hand"] = [
            {
                "slot": 0,
                "visual_hash": "0123456789abcdef",
                "match": {"entity_id": "332004", "name_en": "Strategize"},
            }
        ]
        report = _render_report(
            bundle=bundle,
            verification={"valid": True},
            moments=[],
            frame_records=[],
            source={"name": "fixture.mkv", "sha256": "a" * 64},
            redacted=True,
        )
        self.assertIn("Character Cards", report)
        self.assertIn("Collei", report)
        self.assertIn("Current visible local hand", report)
        self.assertIn("Strategize", report)

    def test_report_has_hand_timeline_and_lifecycle_tables(self) -> None:
        bundle = _bundle()
        bundle["events"].insert(
            -1,
            {
                "seq": 2,
                "at_ms": 1500,
                "kind": "hand_snapshot",
                "actor": "<player>",
                "payload": {
                    "stage": "final_starting_hand",
                    "cards": [{"slot": 0, "match": {"name_en": "Strategize"}}],
                },
                "visibility": "private",
                "confidence": 0.9,
                "evidence": [],
            },
        )
        bundle["events"].insert(
            -1,
            {
                "seq": 3,
                "at_ms": 1600,
                "kind": "card_tuned",
                "actor": "<player>",
                "payload": {"name_en": "Grand Narukami Shrine", "count": 1},
                "visibility": "private",
                "confidence": 0.9,
                "evidence": [],
            },
        )
        report = _render_report(
            bundle=bundle,
            verification={"valid": True},
            moments=[],
            frame_records=[],
            source={"name": "fixture.mkv", "sha256": "a" * 64},
            redacted=True,
        )
        self.assertIn("Initial, Final Starting, and Action Hand timeline", report)
        self.assertIn("Drawn, Tuned, and Discarded Cards", report)
        self.assertIn("Grand Narukami Shrine", report)

    def test_moments_use_observation_time_for_visual_evidence(self) -> None:
        moments = select_proof_moments(_bundle())
        self.assertEqual([item.at_ms for item in moments], [1000, 1250, 2000])
        self.assertEqual(moments[1].events[0]["kind"], "phase_changed")
        self.assertEqual(len(moments[1].evidence), 1)

    def test_build_and_verify_portable_package(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            log_path = root / "source.gil.json"
            video_path = root / "source.mkv"
            output = root / "proof"
            log_path.write_text(json.dumps(_bundle()), encoding="utf-8")
            video_path.write_bytes(b"fixture-video")

            def fake_extract(_video, timestamp, destination, redact=True):
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(f"frame:{timestamp:.3f}:{redact}".encode())

            with (
                patch(
                    "gil_replay.proof.probe_video",
                    return_value={"duration_seconds": 3.0, "width": 1920, "height": 1080},
                ),
                patch("gil_replay.proof.extract_frame", side_effect=fake_extract),
            ):
                manifest = build_proof_package(log_path, video_path, output)

            self.assertEqual(len(manifest["frames"]), 3)
            self.assertTrue((output / "report.html").is_file())
            self.assertTrue((output / "match.gil.json").is_file())
            content = (output / "report.html").read_text(encoding="utf-8")
            self.assertIn("&lt;proof-test&gt;", content)
            self.assertNotIn("<proof-test>", content)
            self.assertIn("frames/001_0000001000ms.jpg", content)
            self.assertTrue(verify_proof_package(output, video_path)["valid"])

            frame = output / manifest["frames"][0]["path"]
            frame.write_bytes(b"changed")
            result = verify_proof_package(output)
            self.assertFalse(result["valid"])
            self.assertTrue(any("file hash mismatch" in value for value in result["errors"]))

    def test_offline_proof_failure_does_not_publish_partial_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            log = root / "match.gil.json"
            video = root / "video.mkv"
            output = root / "proof"
            log.write_text(json.dumps(_bundle()), encoding="utf-8")
            video.write_bytes(b"fixture")
            with (
                patch("gil_replay.proof.probe_video", return_value={
                    "duration_seconds": 3, "width": 160, "height": 90,
                }),
                patch("gil_replay.proof.extract_frame", side_effect=OSError("failed")),
                self.assertRaisesRegex(OSError, "failed"),
            ):
                build_proof_package(log, video, output)
            self.assertFalse(output.exists())
            self.assertEqual(list(root.glob(".gil-proof-*")), [])
            output.mkdir()
            with self.assertRaises(FileExistsError):
                build_proof_package(log, video, output)

    def test_verifier_checks_frame_references_even_after_manifest_reseal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            log_path = root / "source.gil.json"
            video_path = root / "source.mkv"
            output = root / "proof"
            log_path.write_text(json.dumps(_bundle()), encoding="utf-8")
            video_path.write_bytes(b"fixture-video")

            def fake_extract(_video, timestamp, destination, redact=True):
                destination.write_bytes(f"frame:{timestamp}:{redact}".encode())

            with (
                patch("gil_replay.proof.probe_video", return_value={
                    "duration_seconds": 3.0, "width": 1920, "height": 1080,
                }),
                patch("gil_replay.proof.extract_frame", side_effect=fake_extract),
            ):
                manifest = build_proof_package(log_path, video_path, output)
            result = verify_proof_package(output, video_path)
            self.assertTrue(result["valid"], result["errors"])
            self.assertTrue(any("not independently linked" in warning for warning in result["warnings"]))
            for change in ("omit", "timestamp", "source_timestamp", "evidence", "event", "match_id"):
                with self.subTest(change=change):
                    altered = copy.deepcopy(manifest)
                    if change == "omit":
                        altered["frames"].pop()
                    elif change == "timestamp":
                        altered["frames"][0]["at_ms"] += 1
                    elif change == "source_timestamp":
                        altered["frames"][0]["source_at_ms"] += 100
                    elif change == "evidence":
                        altered["frames"][1]["evidence"] = []
                    elif change == "event":
                        altered["frames"][0]["event_seqs"] = []
                    else:
                        altered["log"]["match_id"] = "unrelated-match"
                    altered.pop("seal")
                    altered["seal"] = proof_seal(altered)
                    (output / "manifest.json").write_text(json.dumps(altered), encoding="utf-8")
                    self.assertFalse(verify_proof_package(output)["valid"])

    def test_unsupported_proof_version_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            manifest = {"format": "gil-proof-package", "version": 1}
            manifest["seal"] = proof_seal(manifest)
            (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            result = verify_proof_package(output)
            self.assertFalse(result["valid"])
            self.assertTrue(any("unsupported" in error for error in result["errors"]))

    def test_manifest_seal_is_canonical(self) -> None:
        manifest = {"format": "gil-proof-package", "version": 2}
        manifest["seal"] = proof_seal(manifest)
        self.assertEqual(len(manifest["seal"]), 64)

    def test_manifest_paths_cannot_escape_proof_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory)
            manifest = {
                "format": "gil-proof-package",
                "version": 2,
                "source": {},
                "log": {"path": "../outside.gil.json", "sha256": "0" * 64},
                "report": {"path": "report.html", "sha256": "0" * 64},
                "frames": [],
            }
            manifest["seal"] = proof_seal(copy.deepcopy(manifest))
            (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            result = verify_proof_package(output)
            self.assertFalse(result["valid"])
            self.assertIn("unsafe package path: ../outside.gil.json", result["errors"])

    def test_verifier_rejects_malformed_manifest_without_raising(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory)
            manifest_path = output / "manifest.json"
            for raw in ("{", "[]", '{"frames": NaN}'):
                with self.subTest(raw=raw):
                    manifest_path.write_text(raw, encoding="utf-8")
                    self.assertFalse(verify_proof_package(output)["valid"])

            for field, value in (("log", []), ("report", None), ("frames", None),
                                 ("source", [])):
                with self.subTest(field=field):
                    manifest = {
                        "format": "gil-proof-package",
                        "version": 2,
                        "log": {},
                        "report": {},
                        "frames": [],
                        "source": {},
                    }
                    manifest[field] = value
                    manifest["seal"] = proof_seal(manifest)
                    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                    self.assertFalse(verify_proof_package(output)["valid"])

    def test_verifier_rejects_absolute_and_duplicate_package_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory).resolve()
            log_path = output / "match.gil.json"
            bundle = _bundle()
            log_path.write_text(json.dumps(bundle), encoding="utf-8")
            log = {
                "path": log_path.name,
                "sha256": file_sha256(log_path),
                "bundle_seal": bundle["seal"],
            }
            for path in (str(log_path), log_path.name):
                with self.subTest(path=path):
                    manifest = {
                        "format": "gil-proof-package",
                        "version": 2,
                        "log": log,
                        "report": {"path": path, "sha256": log["sha256"]},
                        "frames": [],
                        "source": {},
                    }
                    manifest["seal"] = proof_seal(manifest)
                    (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                    result = verify_proof_package(output)
                    self.assertFalse(result["valid"])
                    self.assertTrue(any(
                        "unsafe package path" in error or "duplicate" in error
                        for error in result["errors"]
                    ))

    def test_file_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "value.bin"
            path.write_bytes(b"abc")
            self.assertEqual(
                file_sha256(path),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )

    def test_match_recorder_builds_proof_without_retaining_live_video(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory)
            start = BoundaryEvent("match_started", 1000, "tcg_field_stable", 0)
            recorder = MatchRecorder(
                output_directory=output,
                journal_path=output / "session.ndjson",
                session_id="session",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="rtmp://example.invalid/live/private-key?secret=value",
                fps=4.0,
                boundary=start,
                battle_counter_available=False,
                proof_report=True,
            )
            frame = np.full((90, 160, 3), 127, dtype=np.uint8)
            recorder.record_analyzed_frame(1000, frame)
            recorder.record_proof_frame(1000, frame)
            recorder.record_analyzed_frame(2000, frame)
            recorder.record_proof_frame(2000, frame)
            temporary_capture = Path(recorder._proof_temporary.name)
            recorder.end(BoundaryEvent("match_ended", 2000, "source_ended", 2000))

            self.assertIsNotNone(recorder.proof_path)
            self.assertFalse(temporary_capture.exists())
            result = verify_proof_package(recorder.proof_path)
            self.assertTrue(result["valid"], result["errors"])
            source = result["manifest"]["source"]
            self.assertIsNone(source["sha256"])
            self.assertEqual(source["name"], "rtmp://example.invalid")
            self.assertEqual(len(source["analyzed_frames_sha256"]), 64)
            self.assertEqual(source["analyzed_frame_count"], 2)
            supplied_video = output / "unrelated.mkv"
            supplied_video.write_bytes(b"not the retained live stream")
            with_video = verify_proof_package(recorder.proof_path, supplied_video)
            self.assertTrue(with_video["valid"], with_video["errors"])
            self.assertEqual(len(with_video["warnings"]), 1)

    def test_failed_proof_keeps_sealed_log_and_removes_partial_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            recorder = MatchRecorder(
                output_directory=output, journal_path=output / "session.ndjson",
                session_id="proof-failure", match_number=1, observer_id="player",
                opponent_id="opponent", source="fixture.mkv", fps=4,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
                proof_report=True,
            )
            recorder.record_proof_frame(0, np.zeros((90, 160, 3), dtype=np.uint8))
            capture = Path(recorder._proof_temporary.name)

            def fail(_log, _frames, destination, **kwargs):
                destination.mkdir()
                (destination / "partial.txt").write_text("partial", encoding="utf-8")
                raise OSError("simulated report write failure")

            with patch("gil_replay.recorder.build_live_proof_package", side_effect=fail):
                log = recorder.end(BoundaryEvent("match_ended", 1000, "source_ended", 1000))
            self.assertTrue(log.is_file())
            self.assertIsNone(recorder.proof_path)
            self.assertIn("simulated report write failure", recorder.proof_error)
            self.assertFalse(capture.exists())
            self.assertEqual(list(output.glob("*.proof")), [])
            self.assertEqual(list(output.glob(".gil-proof-*")), [])

    def test_match_recorder_hashes_an_unchanged_local_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory)
            source = output / "fixture.mkv"
            source.write_bytes(b"stable-local-source")
            recorder = MatchRecorder(
                output_directory=output,
                journal_path=output / "session.ndjson",
                session_id="local-session",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source=str(source),
                fps=4.0,
                boundary=BoundaryEvent("match_started", 1000, "tcg_field_stable", 0),
                battle_counter_available=False,
                proof_report=True,
            )
            frame = np.full((90, 160, 3), 127, dtype=np.uint8)
            recorder.record_analyzed_frame(1000, frame)
            recorder.record_proof_frame(1000, frame)
            recorder.record_analyzed_frame(2000, frame)
            recorder.record_proof_frame(2000, frame)
            recorder.end(BoundaryEvent("match_ended", 2000, "source_ended", 2000))

            result = verify_proof_package(recorder.proof_path, source)
            self.assertTrue(result["valid"], result["errors"])
            self.assertEqual(result["warnings"], [])
            self.assertEqual(result["manifest"]["source"]["sha256"], file_sha256(source))

    def test_character_identity_retains_its_roster_evidence_frame(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory)
            recorder = MatchRecorder(
                output_directory=output,
                journal_path=output / "session.ndjson",
                session_id="roster-proof",
                match_number=1,
                observer_id="player",
                opponent_id="opponent",
                source="fixture.mkv",
                fps=4.0,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
                proof_report=True,
            )
            frame = np.full((90, 160, 3), 127, dtype=np.uint8)
            recorder.record_character_roster(
                10_000,
                [
                    {
                        "actor_side": "player",
                        "slot": 0,
                        "visual_hash": "0123456789abcdef",
                        "match": {
                            "entity_id": "2201",
                            "name_en": "Rhodeia of Loch",
                            "catalog_revision": "fixture-revision",
                            "confidence": 0.9,
                        },
                    }
                ],
                frame,
            )

            self.assertIn(10_000, recorder._proof_frames)
            recorder._proof_temporary.cleanup()


if __name__ == "__main__":
    unittest.main()
