import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gil_replay import cli


class CliOfflineTests(unittest.TestCase):
    def test_verification_and_catalog_check_do_not_check_npm(self) -> None:
        with TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "snapshot.catalog.json"
            manifest.write_text("{}", encoding="utf-8")
            for args, handler in (
                (["verify", "fixture.gil.json"], "verify_log"),
                (["proof-verify", "proof"], "verify_proof"),
                (["catalog-check", str(manifest)], "check_catalog"),
            ):
                with (
                    self.subTest(command=args[0]),
                    patch("gil_replay.local_catalog.snapshot_manifest", return_value=manifest),
                    patch("gil_replay.npm_catalog.check_npm_version") as check,
                    patch.object(cli, handler, return_value=0) as run,
                ):
                    self.assertEqual(cli.main(args), 0)
                    run.assert_called_once()
                    check.assert_not_called()

    def test_verify_rejects_duplicate_json_keys(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "duplicate.json"
            path.write_text('{"format":"gil-replay","format":"gil-replay"}', encoding="utf-8")
            self.assertEqual(cli.main(["verify", str(path)]), 1)

    def test_stream_proof_failure_has_partial_success_exit_status(self):
        with (
            patch("gil_replay.cli.resolve_default_catalog", return_value=None),
            patch("gil_replay.cli.run_stream_logger", return_value={"proof_failures": [{"error": "failed"}]}),
        ):
            self.assertEqual(cli.main(["stream", "fixture.mkv", "--out", "unused"]), 2)

    def test_explicit_recognition_catalog_retains_freshness_warning(self) -> None:
        with TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "snapshot.catalog.json"
            manifest.write_text("{}", encoding="utf-8")
            with (
                patch("gil_replay.npm_catalog.check_npm_version") as check,
                patch.object(cli, "stream_log", return_value=0),
            ):
                self.assertEqual(cli.main([
                    "stream", "fixture.mkv", "--out", temporary, "--catalog", str(manifest),
                ]), 0)
                check.assert_called_once_with(manifest.resolve())
