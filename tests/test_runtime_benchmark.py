import hashlib
import json
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gil_replay.cli import main
from gil_replay.ledger import LedgerWriter
from gil_replay.runtime_benchmark import run_runtime_benchmark


class RuntimeBenchmarkTests(unittest.TestCase):
    def fixture(self, root):
        source = root / "recording.mkv"
        source.write_bytes(b"synthetic source")
        catalog = Path(__file__).resolve().parents[1] / "catalog" / "example.catalog.json"
        return source, catalog, hashlib.sha256(source.read_bytes()).hexdigest()

    @staticmethod
    def worker(_source, _catalog, output, _fps, _proof, _schema_version):
        writer = LedgerWriter({"match_id": "runtime-fixture", "players": [{"id": "player"}]})
        path = output / "match.gil.json"
        path.write_text(json.dumps(writer.bundle()), encoding="utf-8")
        return {"termination": "eof", "analyzed_frame_count": 2400, "media_seconds": 600,
                "elapsed_seconds": 300, "effective_processing_fps": 8,
                "processing_realtime_factor": 2, "peak_rss_bytes": 1000000,
                "cpu_seconds": 100, "matches": [str(path)], "proof_reports": [],
                "proof_failures": []}

    def test_repeats_and_policy_pass_with_verified_output(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, catalog, digest = self.fixture(root)
            policy = root / "policy.json"
            policy.write_text(json.dumps({"schema_version": 1, "limits": {
                "min_processing_realtime_factor": 1, "min_media_seconds": 600,
                "max_peak_rss_bytes": 2000000,
            }}), encoding="utf-8")
            output = root / "run"
            with patch("gil_replay.runtime_benchmark._run_worker", side_effect=self.worker) as worker:
                result = main(["benchmark-runtime", str(source), "--source-sha256", digest,
                               "--expected-matches", "1", "--catalog", str(catalog),
                               "--out", str(output), "--repeats", "3", "--policy", str(policy)])
            self.assertEqual(result, 0)
            self.assertEqual(worker.call_count, 3)
            report = json.loads((output / "report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertEqual(report["aggregates"]["peak_rss_bytes"]["median"], 1000000)

    def test_missing_metrics_and_interrupted_run_fail_gate(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, catalog, digest = self.fixture(root)
            policy = root / "policy.json"
            policy.write_text(json.dumps({"schema_version": 1, "limits": {
                "max_peak_rss_bytes": 2000000,
            }}), encoding="utf-8")

            def incomplete(*args):
                result = self.worker(*args)
                result.update(termination="interrupted", peak_rss_bytes=None)
                return result

            with patch("gil_replay.runtime_benchmark._run_worker", side_effect=incomplete):
                report = run_runtime_benchmark(source, catalog, root / "run",
                                               expected_sha256=digest, expected_matches=1,
                                               repeats=1, policy_path=policy)
            self.assertFalse(report["passed"])
            self.assertIsNone(report["aggregates"]["peak_rss_bytes"])
            self.assertTrue(any("normal end" in error for error in report["failures"]))
            self.assertTrue(any("max_peak_rss_bytes" in error for error in report["failures"]))

    def test_wrong_source_hash_does_not_launch_worker(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, catalog, _ = self.fixture(root)
            with (
                patch("gil_replay.runtime_benchmark._run_worker") as worker,
                self.assertRaisesRegex(ValueError, "SHA-256 mismatch"),
            ):
                run_runtime_benchmark(source, catalog, root / "run",
                                      expected_sha256="0" * 64, expected_matches=1)
            worker.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required for real decoder smoke test")
    def test_real_worker_on_generated_non_game_video(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, catalog, _ = self.fixture(root)
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi",
                            "-i", "color=c=black:s=160x90:r=4:d=1", "-c:v", "ffv1", str(source)],
                           check=True)
            report = run_runtime_benchmark(source, catalog, root / "run",
                                           expected_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                           expected_matches=0, repeats=2)
            self.assertTrue(report["passed"], report["failures"])
            self.assertEqual(len(report["runs"]), 2)
            self.assertTrue(all(run["metrics"]["analyzed_frame_count"] > 0 for run in report["runs"]))
