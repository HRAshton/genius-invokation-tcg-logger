import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gil_replay.auto import build_auto_bundle


class AutoLogTests(unittest.TestCase):
    def test_auto_log_uses_canonical_stream_bundle(self) -> None:
        bundle = {
            "format": "gil-match-log",
            "schema_version": 3,
            "header": {"match_id": "fixture"},
            "observations": [],
            "events": [],
            "final_state": {},
            "seal": {},
        }

        def fake_stream(_source: str, output: Path, **kwargs):
            destination = output / "fixture.gil.json"
            destination.write_text(json.dumps(bundle), encoding="utf-8")
            self.assertEqual(kwargs["match_id"], "wanted-id")
            self.assertFalse(kwargs["proof_reports"])
            return {"matches": [str(destination)]}

        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            video = Path(temporary) / "fixture.mkv"
            video.write_bytes(b"fixture")
            with patch("gil_replay.auto.run_stream_logger", side_effect=fake_stream):
                result = build_auto_bundle(
                    video,
                    observer_id="player",
                    opponent_id="opponent",
                    match_id="wanted-id",
                )
        self.assertEqual(result, bundle)

    def test_auto_log_rejects_ambiguous_match_count(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            video = Path(temporary) / "fixture.mkv"
            video.write_bytes(b"fixture")
            with (
                patch("gil_replay.auto.run_stream_logger", return_value={"matches": []}),
                self.assertRaisesRegex(RuntimeError, "exactly one detected match"),
            ):
                build_auto_bundle(
                    video,
                    observer_id="player",
                    opponent_id="opponent",
                )


if __name__ == "__main__":
    unittest.main()
