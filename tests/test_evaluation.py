import copy
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gil_replay.evaluation import EvaluationError, evaluate_dataset
from gil_replay.ledger import LedgerWriter


def _header() -> dict:
    return {
        "schema_version": 1,
        "match_id": "evaluation-match",
        "observer_id": "player",
        "players": [
            {
                "id": player,
                "hand_count": 5,
                "deck_count": 30,
                "characters": [{"id": f"{player}.c1", "max_hp": 10}],
                "active_character": f"{player}.c1",
            }
            for player in ("player", "opponent")
        ],
    }


class EvaluationTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[dict, Path, Path]:
        source_root = root / "sources"
        bundle_root = root / "bundles"
        source_root.mkdir()
        (bundle_root / "fixture-one").mkdir(parents=True)
        source = source_root / "fixture.bin"
        source.write_bytes(b"pinned fixture")
        writer = LedgerWriter(_header())
        writer.append(
            at_ms=1000,
            kind="hand_snapshot",
            actor="player",
            payload={
                "stage": "action_field",
                "observed_count": 2,
                "cards": [
                    {"slot": 0, "match": {"name_en": "Known Card"}},
                    {"slot": 1},
                ],
            },
            visibility="private",
        )
        (bundle_root / "fixture-one" / "match.gil.json").write_text(
            json.dumps(writer.bundle()), encoding="utf-8"
        )
        annotations = {
            "schema_version": 1,
            "dataset_id": "unit-golden",
            "fixtures": [
                {
                    "id": "fixture-one",
                    "source": {
                        "file": "fixture.bin",
                        "sha256": hashlib.sha256(b"pinned fixture").hexdigest(),
                    },
                    "bundle": "fixture-one/*.gil.json",
                    "exclusions": {
                        "hidden_opponent_cards": True,
                        "unresolved_ground_truth_identity_scored": False,
                    },
                    "expected": {
                        "round_count": 0,
                        "events": [
                            {
                                "kind": "hand_snapshot",
                                "at_ms": 1000,
                                "actor": "player",
                                "payload": {"stage": "action_field", "observed_count": 2},
                                "identity": ["Known Card", None],
                            }
                        ],
                    },
                }
            ],
        }
        return annotations, bundle_root, source_root

    def test_evaluation_is_deterministic_and_excludes_unresolved_identity(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            annotations, bundles, sources = self._fixture(Path(temporary))
            first = evaluate_dataset(annotations, bundles, source_root=sources)
            second = evaluate_dataset(annotations, bundles, source_root=sources)
            self.assertEqual(first, second)
            self.assertTrue(first["valid"], first)
            self.assertEqual(first["metrics"]["overall"]["identity_expected"], 1)
            self.assertEqual(first["metrics"]["overall"]["identity_unresolved"], 1)

    def test_altered_annotation_fails_semantically_not_integrity(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            annotations, bundles, sources = self._fixture(Path(temporary))
            altered = copy.deepcopy(annotations)
            altered["fixtures"][0]["expected"]["events"][0]["identity"][0] = "Wrong"
            result = evaluate_dataset(altered, bundles, source_root=sources)
            self.assertFalse(result["valid"])
            self.assertTrue(result["integrity_valid"])
            self.assertFalse(result["semantic_valid"])
            self.assertEqual(result["metrics"]["overall"]["false_positives"], 1)
            self.assertEqual(result["metrics"]["overall"]["false_negatives"], 1)

    def test_overlapping_windows_use_global_one_to_one_matching(self) -> None:
        with TemporaryDirectory() as temporary:
            annotations, bundles, sources = self._fixture(Path(temporary))
            writer = LedgerWriter(_header())
            for at_ms in (800, 1100):
                writer.append(at_ms=at_ms, kind="phase_changed", payload={"phase": "roll"})
            (bundles / "fixture-one" / "match.gil.json").write_text(
                json.dumps(writer.bundle()), encoding="utf-8"
            )
            annotations["fixtures"][0]["expected"]["events"] = [
                {"kind": "phase_changed", "at_ms": 1050, "tolerance_ms": 300},
                {"kind": "phase_changed", "at_ms": 1100, "tolerance_ms": 0},
            ]
            result = evaluate_dataset(annotations, bundles, source_root=sources)
            self.assertTrue(result["valid"], result)
            self.assertEqual(result["metrics"]["overall"]["true_positives"], 2)

    def test_identity_match_takes_precedence_over_nearest_timestamp(self) -> None:
        with TemporaryDirectory() as temporary:
            annotations, bundles, sources = self._fixture(Path(temporary))
            writer = LedgerWriter(_header())
            for at_ms, name in ((1000, "Wrong"), (1200, "Known Card")):
                writer.append(
                    at_ms=at_ms, kind="hand_snapshot", actor="player",
                    payload={"stage": "action_field", "observed_count": 2,
                             "cards": [{"match": {"name_en": name}}, {}]},
                )
            (bundles / "fixture-one" / "match.gil.json").write_text(
                json.dumps(writer.bundle()), encoding="utf-8"
            )
            result = evaluate_dataset(annotations, bundles, source_root=sources)
            metrics = result["metrics"]["overall"]
            self.assertEqual(metrics["true_positives"], 1)
            self.assertEqual(metrics["false_positives"], 1)
            self.assertEqual(metrics["false_negatives"], 0)

    def test_explicit_negative_event_kind_counts_false_positives(self) -> None:
        with TemporaryDirectory() as temporary:
            annotations, bundles, sources = self._fixture(Path(temporary))
            expected = annotations["fixtures"][0]["expected"]
            expected["events"] = []
            expected["scored_kinds"] = ["hand_snapshot"]
            result = evaluate_dataset(annotations, bundles, source_root=sources)
            self.assertFalse(result["semantic_valid"])
            self.assertEqual(result["metrics"]["overall"]["false_positives"], 1)

    def test_missing_event_counts_annotated_identity_in_denominator(self) -> None:
        with TemporaryDirectory() as temporary:
            annotations, bundles, sources = self._fixture(Path(temporary))
            annotations["fixtures"][0]["expected"]["events"][0]["at_ms"] = 5000
            result = evaluate_dataset(annotations, bundles, source_root=sources)
            metrics = result["metrics"]["overall"]
            self.assertEqual(metrics["false_negatives"], 1)
            self.assertEqual(metrics["identity_expected"], 1)
            self.assertEqual(metrics["exact_name_accuracy"], 0)

    def test_duplicate_fixture_ids_are_rejected(self) -> None:
        with TemporaryDirectory() as temporary:
            annotations, bundles, sources = self._fixture(Path(temporary))
            annotations["fixtures"].append(copy.deepcopy(annotations["fixtures"][0]))
            with self.assertRaisesRegex(EvaluationError, "Duplicate fixture id"):
                evaluate_dataset(annotations, bundles, source_root=sources)

    def test_glob_cannot_select_symlink_outside_bundle_root(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            annotations, bundles, sources = self._fixture(root)
            path = bundles / "fixture-one" / "match.gil.json"
            outside = root / "outside.gil.json"
            path.replace(outside)
            try:
                path.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("Symbolic links unavailable")
            with self.assertRaisesRegex(EvaluationError, "Path escapes"):
                evaluate_dataset(annotations, bundles, source_root=sources)

    def test_corrupt_bundle_is_reported_as_integrity_failure(self) -> None:
        with TemporaryDirectory() as temporary:
            annotations, bundles, sources = self._fixture(Path(temporary))
            (bundles / "fixture-one" / "match.gil.json").write_text("{", encoding="utf-8")
            result = evaluate_dataset(annotations, bundles, source_root=sources)
            self.assertFalse(result["integrity_valid"])
            self.assertTrue(result["integrity_errors"])

    def test_source_hash_failure_is_distinct_and_paths_cannot_escape(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            annotations, bundles, sources = self._fixture(Path(temporary))
            annotations["fixtures"][0]["source"]["sha256"] = "0" * 64
            result = evaluate_dataset(annotations, bundles, source_root=sources)
            self.assertFalse(result["integrity_valid"])
            self.assertTrue(result["semantic_valid"])
            annotations["fixtures"][0]["source"]["file"] = "../fixture.bin"
            with self.assertRaises(EvaluationError):
                evaluate_dataset(annotations, bundles, source_root=sources)


if __name__ == "__main__":
    unittest.main()
