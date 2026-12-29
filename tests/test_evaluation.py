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
