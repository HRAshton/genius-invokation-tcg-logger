import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gil_replay.benchmark import acceptance_result, run_benchmark
from gil_replay.cli import main
from gil_replay.evaluation import EvaluationError
from gil_replay.ledger import LedgerWriter


class BenchmarkTests(unittest.TestCase):
    def fixture(self, root):
        source = root / "recording.mkv"
        source.write_bytes(b"synthetic recording placeholder")
        catalog = Path(__file__).resolve().parents[1] / "catalog" / "example.catalog.json"
        annotations = root / "annotations.json"
        annotations.write_text(json.dumps({
            "schema_version": 1, "dataset_id": "synthetic",
            "fixtures": [{
                "id": "sample",
                "source": {"file": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
                "expected": {"round_count": 1, "scored_kinds": ["round_started"],
                             "events": [{"kind": "round_started", "at_ms": 1000, "tolerance_ms": 0,
                                         "payload": {"round": 1}}]},
            }],
        }), encoding="utf-8")
        policy = root / "policy.json"
        policy.write_text(json.dumps({
            "schema_version": 1, "targets": {
                "round_started": {"min_precision": 1, "min_recall": 1, "min_expected_events": 1}
            },
        }), encoding="utf-8")
        return annotations, catalog, policy

    @staticmethod
    def bundle():
        writer = LedgerWriter({"schema_version": 1, "match_id": "benchmark-0001",
                               "players": [{"id": "player"}, {"id": "opponent"}]})
        writer.append(at_ms=1000, kind="round_started", payload={"round": 1})
        return writer.bundle()

    def test_benchmark_cli_produces_verified_outputs_and_policy_result(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            annotations, catalog, policy = self.fixture(root)
            output = root / "run"
            with patch("gil_replay.benchmark.build_auto_bundle", return_value=self.bundle()) as analyze:
                result = main(["benchmark", str(annotations), "--sources", str(root),
                               "--catalog", str(catalog), "--out", str(output), "--policy", str(policy)])
            self.assertEqual(result, 0)
            analyze.assert_called_once()
            report = json.loads((output / "report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertEqual(report["evaluation"]["metrics"]["overall"]["recall"], 1)
            self.assertTrue((output / "bundles" / "fixture-0001.gil.json").is_file())
            self.assertEqual(report["inputs"]["annotations_sha256"],
                             hashlib.sha256(annotations.read_bytes()).hexdigest())

    def test_input_hash_failure_prevents_recognition(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            annotations, catalog, _ = self.fixture(root)
            (root / "recording.mkv").write_bytes(b"changed")
            with (
                patch("gil_replay.benchmark.build_auto_bundle") as analyze,
                self.assertRaisesRegex(EvaluationError, "SHA-256 mismatch"),
            ):
                run_benchmark(annotations, root, catalog, root / "run")
            analyze.assert_not_called()
            self.assertFalse((root / "run").exists())

    def test_failed_recognition_cannot_pass_acceptance(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            annotations, catalog, policy = self.fixture(root)
            with patch("gil_replay.benchmark.build_auto_bundle", side_effect=RuntimeError("no match")):
                report = run_benchmark(annotations, root, catalog, root / "run", policy_path=policy)
            self.assertFalse(report["passed"])
            self.assertFalse(report["evaluation"]["integrity_valid"])
            self.assertTrue(any("no match" in error for error in report["acceptance"]["failures"]))

    def test_gate_rejects_missing_detector_undefined_metric_and_state_mismatch(self):
        evaluation = {
            "integrity_errors": [], "state_errors": ["round count mismatch"],
            "metrics": {"overall": {"true_positives": 0, "false_negatives": 0, "recall": None},
                        "per_detector": {}},
        }
        result = acceptance_result(evaluation, {"schema_version": 1, "targets": {
            "overall": {"min_recall": 0.9, "min_expected_events": 1},
            "roster": {"min_exact_name_accuracy": 0.9},
        }})
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["failures"]), 4)
