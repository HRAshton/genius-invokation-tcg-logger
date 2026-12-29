import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from gil_replay.analysis import FrameAnalysis
from gil_replay.boundaries import BoundaryConfig, BoundaryEvent
from gil_replay.canonical import jcs_bytes, replay_seal, sha256_value
from gil_replay.journal import recover_journal
from gil_replay.ledger import LedgerWriter, verify_bundle
from gil_replay.proof import verify_proof_package
from gil_replay.recorder import MatchRecorder
from gil_replay.state import ReplayError
from gil_replay.stream import run_stream_logger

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

    def test_legacy_versions_are_rejected_even_with_current_seal(self):
        for version in (1, 2, 3, 5):
            with self.subTest(version=version):
                bundle = writer_v4().bundle()
                header = bundle["header"]
                header["schema_version"] = version
                with self.assertRaises(ReplayError):
                    LedgerWriter(header)
                bundle["schema_version"] = version
                bundle["final_state"]["schema_version"] = version
                bundle.pop("seal")
                bundle["seal"] = replay_seal(bundle)
                self.assertFalse(verify_bundle(bundle)["valid"])

    def test_jcs_seal_is_required(self):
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


    @unittest.skipUnless(shutil.which("node"), "Node.js required for independent JCS check")
    def test_node_canonicalizes_v4_replay_to_the_same_seal(self):
        # Recursive string assembly avoids JS integer-key insertion ordering.
        # JS string sort uses UTF-16 code units, as RFC 8785 requires.
        script = """
const fs = require('node:fs');
const crypto = require('node:crypto');
const canonical = v => v === null || typeof v !== 'object'
  ? JSON.stringify(v)
  : Array.isArray(v)
    ? '[' + v.map(canonical).join(',') + ']'
    : '{' + Object.keys(v).sort().map(k => JSON.stringify(k) + ':' + canonical(v[k])).join(',') + '}';
const body = JSON.parse(fs.readFileSync(0, 'utf8'));
delete body.seal;
process.stdout.write(crypto.createHash('sha256').update(canonical(body), 'utf8').digest('hex'));
"""
        writer = writer_v4()
        writer.observe(at_ms=0, kind="conformance", detector="test", confidence=1,
                       value={"\U0001f600": [1.0, -0.0, 1e-7, 1e20], "\ue000": "雪",
                              "2": {"10": True, "1": None}})
        bundle = writer.bundle()
        result = subprocess.run(["node", "-e", script], input=json.dumps(bundle),
                                capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout, bundle["seal"])

    def test_v4_stream_journal_and_proof_round_trip(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            frame = np.zeros((90, 160, 3), dtype=np.uint8)
            frames = ((at_ms, frame) for at_ms in (0, 500, 1000, 1500))
            with (
                patch("gil_replay.stream.iter_stream_frames", return_value=frames),
                patch("gil_replay.stream.StreamFrameAnalyzer") as analyzer,
            ):
                analyzer.return_value.analyze.side_effect = (
                    lambda at_ms, _: FrameAnalysis(at_ms, {"score": 0.9}, None, 0, {})
                )
                analyzer.return_value.battle_detector.available = False
                summary = run_stream_logger("fixture.mkv", root,
                                            proof_reports=True,
                                            boundary_config=BoundaryConfig(enter_ms=500))
            self.assertEqual(summary["replay_schema_version"], 4)
            self.assertEqual(summary["proof_failures"], [])
            self.assertEqual(len(summary["matches"]), 1)
            path = Path(summary["matches"][0])
            bundle = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(bundle["schema_version"], 4)
            self.assertIsNone(bundle["final_state"]["players"]["player"]["hand_count"])
            self.assertIsNone(bundle["final_state"]["battle"]["index"])
            self.assertTrue(verify_bundle(bundle)["valid"])
            recovered = recover_journal(Path(summary["journal"]))
            self.assertEqual(recovered["matches"][0]["bundle"], bundle)
            proof_path = Path(summary["proof_reports"][0]).parent
            verification = verify_proof_package(proof_path)
            self.assertTrue(verification["valid"], verification["errors"])
            self.assertEqual(verification["manifest"]["version"], 2)
            try:
                from jsonschema import Draft202012Validator
            except ImportError:
                pass
            else:
                schema = json.loads((CONTRACTS / "proof-v2.schema.json").read_text(encoding="utf-8"))
                Draft202012Validator(schema).validate(verification["manifest"])
            consumer = CONTRACTS.parents[2] / "tools" / "read_replay.py"
            result = subprocess.run([sys.executable, "-I", str(consumer), str(proof_path)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_recorder_does_not_infer_draws_from_unknown_hand_or_deck(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            recorder = MatchRecorder(
                output_directory=root, journal_path=root / "session.ndjson",
                session_id="nullable", match_number=1, observer_id="player",
                opponent_id="opponent", source="fixture.mkv", fps=4,
                boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
            )
            recorder.semantic_phase = "action"
            cards = [{"slot": 0, "visual_hash": "0000000000000000", "candidates": []}]
            geometry = {"count": 1, "confidence": 0.96, "edge_positions": [0.4, 0.5]}
            recorder.record_action_hand(1000, cards, count_observation=geometry)
            recorder.record_action_hand(1500, cards, count_observation=geometry)
            player = recorder.writer.state["players"]["player"]
            self.assertEqual(player["hand_count"], 1)
            self.assertIsNone(player["deck_count"])
            self.assertFalse(any(e["kind"] == "cards_drawn" for e in recorder.writer.events))
            path = recorder.end(BoundaryEvent("match_ended", 2000, "source_ended", 2000))
            self.assertTrue(verify_bundle(json.loads(path.read_text(encoding="utf-8")))["valid"])
