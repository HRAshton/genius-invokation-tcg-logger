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
