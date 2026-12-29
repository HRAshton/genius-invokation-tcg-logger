import json
import unittest
from pathlib import Path

from gil_replay.canonical import jcs_bytes, replay_seal, sha256_value
from gil_replay.ledger import LedgerWriter, verify_bundle
from gil_replay.state import ReplayError

CONTRACTS = Path(__file__).resolve().parents[1] / "src" / "gil_replay" / "contracts"


def writer_v4():
    return LedgerWriter({"schema_version": 4, "match_id": "nullable",
                         "players": [{"id": "player", "characters": [{"id": "slot-1"}]},
                                     {"id": "opponent"}]})


class ReplayV4Tests(unittest.TestCase):
    def test_unknown_initial_state_and_relative_events(self):
        writer = writer_v4()
        player = writer.state["players"]["player"]
        for key in ("hand_count", "deck_count", "dice_total", "active_character", "ended_round"):
            self.assertIsNone(player[key])
        for key in ("hp", "max_hp", "energy", "max_energy", "defeated", "auras"):
            self.assertIsNone(player["characters"]["slot-1"][key])
        self.assertIsNone(writer.state["round"])
        self.assertIsNone(writer.state["phase"])
        writer.append(at_ms=0, kind="battle_started", payload={"index": 1, "inferred": True})
        self.assertIsNone(writer.state["battle"]["index"])
        writer.append(at_ms=1, kind="cards_drawn", actor="player", payload={"count": 2})
        writer.append(at_ms=2, kind="dice_generated", actor="player", payload={"faces": ["pyro"]})
        writer.append(at_ms=3, kind="damage", payload={"target_player": "player", "amount": 3})
        writer.append(at_ms=4, kind="damage", payload={"target_player": "player",
                      "target_character": "slot-1", "amount": 3})
        player = writer.state["players"]["player"]
        self.assertIsNone(player["active_character"])
        self.assertIsNone(player["characters"]["slot-1"]["hp"])
        self.assertIsNone(player["hand_count"])
        self.assertIsNone(player["deck_count"])
        self.assertIsNone(player["dice_total"])
        self.assertTrue(verify_bundle(writer.bundle())["valid"])

    def test_observations_establish_known_values_without_guessing_other_fields(self):
        writer = writer_v4()
        writer.append(at_ms=0, kind="round_started", payload={"round": 1})
        writer.append(at_ms=1, kind="hand_snapshot", actor="player",
                      payload={"cards": [], "observed_count": 4})
        writer.append(at_ms=2, kind="cards_drawn", actor="player", payload={"count": 1})
        writer.append(at_ms=3, kind="dice_pool_observed", actor="player",
                      payload={"faces": ["pyro"], "count": 2})
        writer.append(at_ms=4, kind="dice_spent", actor="player", payload={"count": 1})
        writer.append(at_ms=5, kind="energy_changed",
                      payload={"player_id": "player", "character_id": "slot-1", "value": 2})
        writer.append(at_ms=6, kind="battle_counter_observed", payload={"index": 2, "total": 3})
        player = writer.state["players"]["player"]
        self.assertEqual(player["hand_count"], 5)
        self.assertIsNone(player["deck_count"])
        self.assertEqual(player["dice_total"], 1)
        self.assertEqual(player["characters"]["slot-1"]["energy"], 2)
        self.assertIsNone(player["characters"]["slot-1"]["max_energy"])
        self.assertEqual(writer.state["battle"]["index"], 2)
        self.assertTrue(verify_bundle(writer.bundle())["valid"])

    def test_absolute_observation_and_unobserved_round_draw(self):
        writer = writer_v4()
        writer.append(at_ms=1, kind="character_state_observed",
                      payload={"player_id": "player", "character_id": "slot-1", "hp": 8})
        writer.append(at_ms=2, kind="damage", payload={"target_player": "player",
                      "target_character": "slot-1", "amount": 2})
        self.assertEqual(writer.state["players"]["player"]["characters"]["slot-1"]["hp"], 6)
        writer.append(at_ms=3, kind="player_counts_observed", actor="player",
                      payload={"hand_count": 4, "deck_count": 20})
        writer.append(at_ms=4, kind="round_started",
                      payload={"round": 2, "unobserved_round_draw": True})
        self.assertIsNone(writer.state["players"]["player"]["hand_count"])
        self.assertIsNone(writer.state["players"]["player"]["deck_count"])
        self.assertTrue(verify_bundle(writer.bundle())["valid"])

    def test_conflicting_count_becomes_unknown_and_negative_count_is_invalid(self):
        writer = writer_v4()
        writer.append(at_ms=0, kind="hand_snapshot", actor="player", payload={"observed_count": 1})
        writer.append(at_ms=1, kind="card_discarded", actor="player", payload={"count": 2})
        self.assertIsNone(writer.state["players"]["player"]["hand_count"])
        with self.assertRaises(ReplayError):
            writer.append(at_ms=2, kind="cards_drawn", actor="player", payload={"count": -1})

    def test_jcs_seal_and_legacy_seal_are_versioned(self):
        legacy = json.loads((CONTRACTS / "synthetic-v3.gil.json").read_text(encoding="utf-8"))
        self.assertTrue(verify_bundle(legacy)["valid"])
        writer = writer_v4()
        writer.observe(at_ms=0, kind="numeric-vector",
                       value={"numbers": [1.0, -0.0, 1e-7, 1e20], "é": "雪"},
                       confidence=1, detector="test")
        bundle = writer.bundle()
        body = {key: value for key, value in bundle.items() if key != "seal"}
        self.assertEqual(bundle["seal"], replay_seal(body))
        self.assertNotEqual(bundle["seal"], sha256_value(body))
        self.assertTrue(verify_bundle(bundle)["valid"])
        bundle["seal"] = sha256_value(body)
        self.assertFalse(verify_bundle(bundle)["valid"])
        self.assertEqual(jcs_bytes({"numbers": [1.0, -0.0, 1e-7, 1e20], "é": "雪"}),
                         '{"numbers":[1,0,1e-7,100000000000000000000],"é":"雪"}'.encode())
        with self.assertRaises(ValueError):
            jcs_bytes({"integer": 2**53})

    def test_v4_schema_accepts_nullable_state(self):
        try:
            from jsonschema import Draft202012Validator
        except ImportError:
            self.skipTest("jsonschema unavailable")
        schema = json.loads((CONTRACTS / "replay-v4.schema.json").read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(writer_v4().bundle())
