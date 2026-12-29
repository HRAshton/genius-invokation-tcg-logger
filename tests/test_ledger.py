import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gil_replay.catalog import CardCatalog
from gil_replay.ledger import LedgerWriter, verify_bundle
from gil_replay.state import ReplayError


def header(observer: str = "p1", *, schema_version: int = 4, catalog: dict | None = None) -> dict:
    result = {
        "schema_version": schema_version,
        "match_id": "match-test",
        "observer_id": observer,
        "players": [
            {
                "id": "p1",
                "hand_count": 5,
                "deck_count": 30,
                "characters": [{"id": "p1.c1", "hp": 10, "max_hp": 10}],
                "active_character": "p1.c1",
            },
            {
                "id": "p2",
                "hand_count": 5,
                "deck_count": 30,
                "characters": [{"id": "p2.c1", "hp": 10, "max_hp": 10}],
                "active_character": "p2.c1",
            },
        ],
    }
    if catalog is not None:
        result["catalog"] = catalog
    return result


class LedgerTests(unittest.TestCase):
    def test_hand_snapshot_can_reconcile_observed_count(self) -> None:
        writer = LedgerWriter(header(schema_version=4))
        writer.append(
            at_ms=1000,
            kind="hand_snapshot",
            actor="p1",
            payload={"stage": "action_field", "observed_count": 7, "cards": []},
            visibility="private",
        )
        self.assertEqual(writer.state["players"]["p1"]["hand_count"], 7)

    def test_tuned_card_is_removed_from_candidate_only_visible_hand(self) -> None:
        writer = LedgerWriter(header(schema_version=4))
        writer.append(
            at_ms=1000,
            kind="hand_snapshot",
            actor="p1",
            payload={
                "stage": "action_field",
                "observed_count": 5,
                "cards": [
                    {
                        "slot": 0,
                        "candidates": [{"entity_id": "card.tuned", "name_en": "Tuned card"}],
                    }
                ],
            },
            visibility="private",
        )
        writer.append(
            at_ms=2000,
            kind="card_tuned",
            actor="p1",
            payload={"card_id": "card.tuned", "name_en": "Tuned card", "count": 1},
            visibility="private",
        )
        self.assertEqual(writer.state["players"]["p1"]["hand_count"], 4)
        self.assertEqual(writer.state["players"]["p1"]["visible_hand"], [])

    def test_unresolved_tuning_changes_count_without_guessing_visible_identity(self) -> None:
        writer = LedgerWriter(header(schema_version=4))
        writer.append(
            at_ms=1000,
            kind="hand_snapshot",
            actor="p1",
            payload={
                "stage": "action_field",
                "observed_count": 5,
                "cards": [{"slot": 0, "candidates": [{"entity_id": "maybe"}]}],
            },
            visibility="private",
        )
        writer.append(
            at_ms=2000,
            kind="card_tuned",
            actor="p1",
            payload={"count": 1, "identity_status": "unresolved"},
            visibility="private",
        )
        self.assertEqual(writer.state["players"]["p1"]["hand_count"], 4)
        self.assertEqual(len(writer.state["players"]["p1"]["visible_hand"]), 1)

    def test_confirmed_tuning_does_not_double_decrement_reconciled_hand(self) -> None:
        writer = LedgerWriter(header(schema_version=4))
        writer.append(
            at_ms=1000,
            kind="hand_snapshot",
            actor="p1",
            payload={"stage": "action_field", "observed_count": 4, "cards": []},
            visibility="private",
        )
        writer.append(
            at_ms=900,
            kind="card_tuned",
            actor="p1",
            payload={"count": 1, "state_already_reconciled": True},
            visibility="private",
        )
        self.assertEqual(writer.state["players"]["p1"]["hand_count"], 4)

    def build_bundle(self, observer: str = "p1") -> dict:
        writer = LedgerWriter(header(observer))
        evidence = writer.observe(
            at_ms=1000,
            kind="phase",
            value="roll",
            confidence=0.99,
            detector="test",
        )
        writer.append(
            at_ms=1000,
            kind="round_started",
            actor=None,
            payload={"round": 1, "phase": "roll"},
            evidence=[evidence],
        )
        writer.append(
            at_ms=2000,
            kind="dice_rolled",
            actor="p1",
            payload={"faces": ["pyro", "hydro", "omni"]},
            visibility="private",
        )
        writer.append(
            at_ms=3000,
            kind="damage",
            actor="p1",
            payload={
                "target_player": "p2",
                "target_character": "p2.c1",
                "amount": 3,
                "element": "pyro",
            },
        )
        return writer.bundle()

    def test_bundle_reduces_and_verifies(self) -> None:
        bundle = self.build_bundle()
        verification = verify_bundle(bundle)
        self.assertTrue(verification["valid"], verification["errors"])
        self.assertEqual(
            verification["final_state"]["players"]["p2"]["characters"]["p2.c1"]["hp"], 7
        )

    def test_tampering_breaks_hash_chain(self) -> None:
        bundle = self.build_bundle()
        tampered = copy.deepcopy(bundle)
        tampered["events"][2]["payload"]["amount"] = 9
        verification = verify_bundle(tampered)
        self.assertFalse(verification["valid"])
        self.assertTrue(any("mismatch" in error for error in verification["errors"]))

    def test_dice_spent_can_use_previously_unidentified_dice(self) -> None:
        writer = LedgerWriter(header())
        writer.append(at_ms=0, kind="dice_pool_set", actor="p1",
                      payload={"count": 3, "faces": ["pyro"]})
        writer.append(at_ms=1, kind="dice_spent", actor="p1",
                      payload={"count": 1, "faces": ["hydro"]})
        player = writer.state["players"]["p1"]
        self.assertEqual(player["dice"], {"pyro": 1})
        self.assertEqual(player["dice_total"], 2)
        self.assertTrue(verify_bundle(writer.bundle())["valid"])

    def test_unidentified_spend_keeps_only_guaranteed_face_counts(self) -> None:
        writer = LedgerWriter(header())
        writer.append(at_ms=0, kind="dice_pool_set", actor="p1",
                      payload={"faces": ["pyro", "pyro", "hydro"]})
        writer.append(at_ms=1, kind="dice_spent", actor="p1", payload={"count": 1})
        player = writer.state["players"]["p1"]
        self.assertEqual(player["dice"], {"pyro": 1})
        self.assertEqual(player["dice_total"], 2)
        self.assertTrue(verify_bundle(writer.bundle())["valid"])

    def test_impossible_dice_changes_do_not_mutate_ledger(self) -> None:
        writer = LedgerWriter(header())
        writer.append(at_ms=0, kind="dice_pool_set", actor="p1",
                      payload={"faces": ["pyro", "hydro"]})
        original = writer.bundle()
        for kind, payload in (
            ("dice_spent", {"faces": ["cryo"]}),
            ("dice_spent", {"count": -1}),
            ("dice_spent", {"count": 1, "faces": ["pyro", "hydro"]}),
            ("dice_spent", {"count": 3}),
            ("dice_generated", {"count": -1}),
            ("dice_generated", {"count": 0, "faces": ["pyro"]}),
        ):
            with self.subTest(kind=kind, payload=payload), self.assertRaises(ReplayError):
                writer.append(at_ms=1, kind=kind, actor="p1", payload=payload)
            self.assertEqual(writer.bundle(), original)

    def test_invalid_initial_state_is_rejected(self) -> None:
        for case in ("duplicate_player", "duplicate_character", "unknown_active",
                     "negative_hand", "negative_hp"):
            with self.subTest(case=case):
                value = header()
                player = value["players"][0]
                if case == "duplicate_player":
                    value["players"].append(copy.deepcopy(player))
                elif case == "duplicate_character":
                    player["characters"].append(copy.deepcopy(player["characters"][0]))
                elif case == "unknown_active":
                    player["active_character"] = "missing"
                elif case == "negative_hand":
                    player["hand_count"] = -1
                else:
                    player["characters"][0]["max_hp"] = -1
                with self.assertRaises(ReplayError):
                    LedgerWriter(value)

    def test_verifier_rejects_malformed_bundle_shapes(self) -> None:
        for key, value in (
            ("header", []),
            ("observations", None),
            ("observations", [None]),
            ("events", {}),
            ("events", [None]),
        ):
            with self.subTest(key=key, value=value):
                bundle = self.build_bundle()
                bundle[key] = value
                self.assertFalse(verify_bundle(bundle)["valid"])
        self.assertFalse(verify_bundle([])["valid"])

    def test_verifier_rejects_ambiguous_or_invalid_evidence(self) -> None:
        from gil_replay.canonical import replay_seal

        for case in ("duplicate", "missing_id", "unhashable_reference", "wrong_format",
                     "schema_mismatch"):
            with self.subTest(case=case):
                bundle = self.build_bundle()
                if case == "duplicate":
                    duplicate = copy.deepcopy(bundle["observations"][0])
                    duplicate["seq"] = 1
                    bundle["observations"].append(duplicate)
                elif case == "missing_id":
                    bundle["observations"][0].pop("id")
                elif case == "unhashable_reference":
                    bundle["events"][0]["evidence"] = [{}]
                elif case == "wrong_format":
                    bundle["format"] = "other"
                else:
                    bundle["schema_version"] = 3
                bundle.pop("seal")
                bundle["seal"] = replay_seal(bundle)
                self.assertFalse(verify_bundle(bundle)["valid"])

    def test_resealed_structurally_invalid_bundles_are_rejected(self):
        from gil_replay.canonical import replay_seal

        for case in ("version", "timestamp", "confidence", "missing_detector",
                     "missing_payload", "duplicate_evidence", "boolean_sequence"):
            with self.subTest(case=case):
                bundle = self.build_bundle()
                if case == "version":
                    for item in (bundle, bundle["header"], bundle["final_state"]):
                        item["schema_version"] = 99
                elif case == "timestamp":
                    bundle["events"][0]["at_ms"] = -1
                elif case == "confidence":
                    bundle["observations"][0]["confidence"] = 1.5
                elif case == "missing_detector":
                    bundle["observations"][0].pop("detector")
                elif case == "missing_payload":
                    bundle["events"][0].pop("payload")
                elif case == "duplicate_evidence":
                    bundle["events"][0]["evidence"] *= 2
                else:
                    bundle["events"][0]["seq"] = False
                bundle.pop("seal")
                bundle["seal"] = replay_seal(bundle)
                self.assertFalse(verify_bundle(bundle)["valid"])

    def test_lifecycle_and_negative_damage_are_rejected(self):
        writer = LedgerWriter(header())
        writer.append(at_ms=0, kind="round_started", payload={"round": 5})
        with self.assertRaisesRegex(ReplayError, "backwards"):
            writer.append(at_ms=10, kind="round_started", payload={"round": 2})
        with self.assertRaisesRegex(ReplayError, "negative"):
            writer.append(at_ms=20, kind="damage",
                          payload={"target_player": "p1", "amount": -1})
        writer.append(at_ms=30, kind="match_ended", payload={})
        for kind, payload in (("match_ended", {}), ("round_started", {"round": 6})):
            with self.assertRaisesRegex(ReplayError, "after match end"):
                writer.append(at_ms=40, kind=kind, payload=payload)

    def test_verifier_rejects_nonfinite_values(self) -> None:
        bundle = self.build_bundle()
        bundle["observations"][0]["confidence"] = float("nan")
        self.assertFalse(verify_bundle(bundle)["valid"])

    def test_schema_four_card_play_records_catalog_type(self) -> None:
        manifest = {
            "schema_version": 2,
            "catalog_id": "test-catalog",
            "game_version": "6.2",
            "revision": "abc123",
            "source": {},
            "cards": [
                {
                    "id": "card.food",
                    "names": {"en": "Test Food"},
                    "card_type": "event",
                    "card_subtypes": ["food"],
                    "cost": {"unaligned": 1},
                }
            ],
        }
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            path = Path(temporary) / "catalog.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            catalog = CardCatalog.load(path)
            writer = LedgerWriter(header(schema_version=4, catalog=catalog.summary()))
            writer.append(
                at_ms=1000,
                kind="hand_snapshot",
                actor="p1",
                payload={
                    "stage": "test",
                    "cards": [
                        {
                            "slot": 0,
                            "match": {
                                "entity_id": "card.food",
                                "name_en": "Test Food",
                            },
                        }
                    ],
                },
                visibility="private",
            )
            writer.append_card_played(
                at_ms=2500,
                actor="p1",
                card_id="card.food",
                catalog=catalog,
                extra_payload={"target_character": "p1.c1"},
            )
            bundle = writer.bundle()
            self.assertTrue(verify_bundle(bundle, catalog=catalog)["valid"])
            changed_manifest = copy.deepcopy(manifest)
            changed_manifest["cards"][0]["names"]["en"] = "Wrong catalog name"
            wrong = CardCatalog(changed_manifest, path)
            self.assertFalse(verify_bundle(bundle, catalog=wrong)["valid"])
        event = next(item for item in bundle["events"] if item["kind"] == "card_played")
        self.assertEqual(bundle["schema_version"], 4)
        self.assertEqual(event["payload"]["card_type"], "event")
        self.assertEqual(event["payload"]["card_subtypes"], ["food"])
        self.assertEqual(bundle["final_state"]["players"]["p1"]["hand_count"], 4)
        self.assertEqual(bundle["final_state"]["players"]["p1"]["visible_hand"], [])
        self.assertEqual(
            bundle["final_state"]["players"]["p1"]["played_cards"][0]["card_id"],
            "card.food",
        )
        self.assertTrue(verify_bundle(bundle)["valid"])

    def test_schema_four_rejects_card_play_without_type(self) -> None:
        writer = LedgerWriter(
            header(
                schema_version=4,
                catalog={
                    "catalog_id": "test",
                    "game_version": "6.2",
                    "revision": "abc",
                },
            )
        )
        with self.assertRaises(ReplayError):
            writer.append(
                at_ms=1000,
                kind="card_played",
                actor="p1",
                payload={"card_id": "x", "count": 1},
            )

    def test_schema_four_rejects_card_catalog_revision_mismatch(self) -> None:
        catalog_header = {
            "catalog_id": "test",
            "game_version": "6.2",
            "revision": "header-revision",
        }
        writer = LedgerWriter(header(schema_version=4, catalog=catalog_header))
        with self.assertRaises(ReplayError):
            writer.append(
                at_ms=1000,
                kind="card_played",
                actor="p1",
                payload={
                    "card_id": "x",
                    "card_type": "support",
                    "card_subtypes": ["location"],
                    "count": 1,
                    "catalog_ref": {
                        "catalog_id": "test",
                        "game_version": "6.2",
                        "revision": "different-revision",
                        "record_sha256": "0" * 64,
                    },
                },
            )


if __name__ == "__main__":
    unittest.main()
