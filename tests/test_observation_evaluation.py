"""Observation metrics require explicit annotations and unknown-field paths."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gil_replay.benchmark import acceptance_result, run_benchmark
from gil_replay.evaluation import EvaluationError, _observation_metrics, evaluate_dataset
from gil_replay.ledger import LedgerWriter


class ObservationEvaluationTests(unittest.TestCase):
    def test_metrics_do_not_treat_missing_as_zero_or_score_unlisted_kinds(self):
        expected = [{"kind": "field", "at_ms": 100, "value": {"hp": 7}}]
        actual = [
            {"kind": "field", "at_ms": 110, "value": {"hp": 7, "id": None}, "detector": "a"},
            {"kind": "field", "at_ms": 300, "value": {"hp": None}, "detector": "a"},
            {"kind": "other", "at_ms": 100, "value": {}, "detector": "b"},
        ]
        metrics = _observation_metrics(expected, actual, [], {"field": ["hp", "id"]})
        self.assertEqual(set(metrics), {"field"})
        self.assertEqual(metrics["field"]["precision"], 0.5)
        self.assertEqual(metrics["field"]["recall"], 1)
        self.assertEqual(metrics["field"]["unknown_rate"], 0.75)

    def test_invalid_annotations_are_rejected(self):
        with self.assertRaises(EvaluationError):
            _observation_metrics([{"kind": "field", "at_ms": True, "value": {}}], [], [], {})
        with self.assertRaises(EvaluationError):
            _observation_metrics([], [], [], {"field": ["a..b"]})

    def test_observation_gates_fail_on_missing_metrics(self):
        policy = {"schema_version": 1, "targets": {}, "observation_targets": {
            "field": {"min_precision": 0.9, "min_expected": 2, "max_unknown_rate": 0.2}}}
        evaluation = {"integrity_errors": [], "state_errors": [], "metrics": {},
                      "observation_metrics": {"per_kind": {"field": {
                          "true_positives": 2, "false_negatives": 0,
                          "precision": 1, "unknown_rate": None}}}}
        result = acceptance_result(evaluation, policy)
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["failures"]), 1)
        evaluation["observation_metrics"]["per_kind"]["field"]["unknown_rate"] = 0
        self.assertTrue(acceptance_result(evaluation, policy)["passed"])

    def test_optional_metrics_are_integrated_with_verified_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.bin"
            source.write_bytes(b"synthetic")
            writer = LedgerWriter({"schema_version": 4, "match_id": "metrics", "observer_id": "p",
                                   "players": [{"id": "p", "characters": []}]})
            writer.observe(at_ms=100, kind="field", value={"hp": 7}, confidence=0.8, detector="test")
            (root / "bundle.json").write_text(json.dumps(writer.bundle()), encoding="utf-8")
            fixture = {"id": "one", "source": {"file": source.name,
                       "sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
                       "bundle": "bundle.json", "expected": {"round_count": 0,
                       "observations": [{"kind": "field", "at_ms": 100, "value": {"hp": 7}}],
                       "unknown_observation_paths": {"field": ["hp"]}}}
            result = evaluate_dataset({"schema_version": 1, "fixtures": [fixture]}, root, source_root=root)
            self.assertTrue(result["valid"], result)
            self.assertEqual(result["observation_metrics"]["per_kind"]["field"]["recall"], 1)
            fixture["expected"]["observations"][0]["value"]["hp"] = 8
            self.assertFalse(evaluate_dataset({"schema_version": 1, "fixtures": [fixture]}, root)["valid"])

    def test_observation_only_benchmark_and_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mkv"
            source.write_bytes(b"synthetic")
            writer = LedgerWriter({"schema_version": 4, "match_id": "metrics",
                                   "players": [{"id": "p"}]})
            writer.observe(at_ms=100, kind="field", value={"hp": 7}, confidence=0.8, detector="test")
            annotations = {"schema_version": 1, "fixtures": [{"id": "one", "source": {
                "file": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
                "expected": {"round_count": 0, "observations": [{"kind": "field", "at_ms": 100,
                             "value": {"hp": 7}}], "unknown_observation_paths": {"field": ["hp"]}}}]}
            annotation_path, policy = root / "annotations.json", root / "policy.json"
            annotation_path.write_text(json.dumps(annotations), encoding="utf8")
            policy.write_text(json.dumps({"schema_version": 1, "targets": {}, "observation_targets": {
                "field": {"min_recall": 1, "max_unknown_rate": 0}}}), encoding="utf8")
            catalog = Path(__file__).resolve().parents[1] / "catalog" / "example.catalog.json"
            with patch("gil_replay.benchmark.build_auto_bundle", return_value=writer.bundle()):
                report = run_benchmark(annotation_path, root, catalog, root / "run", policy_path=policy)
            self.assertTrue(report["passed"], report)
