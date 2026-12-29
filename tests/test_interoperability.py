import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from gil_replay.ledger import LedgerWriter, verify_bundle
from gil_replay.proof import build_live_proof_package, select_proof_moments, verify_proof_package

try:
    from jsonschema import Draft202012Validator
except ImportError:
    Draft202012Validator = None

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "src" / "gil_replay" / "contracts"
CONSUMER = ROOT / "tools" / "read_replay.py"


class InteroperabilityTests(unittest.TestCase):
    def consume(self, path):
        # -I ignores PYTHONPATH and user site-packages; this consumer is a
        # standalone script and must work without importing GIL.
        return subprocess.run([sys.executable, "-I", str(CONSUMER), str(path)],
                              capture_output=True, text=True, encoding="utf-8")

    def fixture(self):
        return json.loads((CONTRACTS / "synthetic-v3.gil.json").read_text(encoding="utf-8"))

    def test_golden_replay_matches_writer_and_independent_consumer(self):
        bundle = self.fixture()
        writer = LedgerWriter(bundle["header"])
        observation = bundle["observations"][0]
        writer.observe(**{key: observation[key] for key in
                          ("at_ms", "kind", "value", "confidence", "detector", "region")})
        for event in bundle["events"]:
            writer.append(**{key: value for key, value in event.items() if key != "seq"})
        self.assertEqual(writer.bundle(), bundle)
        self.assertTrue(verify_bundle(bundle)["valid"])
        result = self.consume(CONTRACTS / "synthetic-v3.gil.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {
            "match_id": "synthetic-interop", "round": 1, "winner": None,
            "events": 5, "observations": 1, "private_events": 0,
        })

    def test_proof_is_portable_and_tampering_is_detected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = self.fixture()
            log = CONTRACTS / "synthetic-v3.gil.json"
            frame = root / "synthetic.jpg"
            Image.new("RGB", (32, 18), (50, 80, 100)).save(frame)
            moments = select_proof_moments(bundle)
            self.assertTrue(moments)
            output = root / "proof"
            manifest = build_live_proof_package(
                log, {moment.at_ms: frame for moment in moments}, output,
                source_name="synthetic", analyzed_frame_count=len(moments),
            )
            if Draft202012Validator is not None:
                self.validate_schema("proof-v1.schema.json", manifest)
            moved = root / "moved"
            output.rename(moved)
            self.assertTrue(verify_proof_package(moved)["valid"])
            result = self.consume(moved)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["match_id"], "synthetic-interop")
            with (moved / manifest["frames"][0]["path"]).open("ab") as stream:
                stream.write(b"tampered")
            self.assertNotEqual(self.consume(moved).returncode, 0)
            self.assertFalse(verify_proof_package(moved)["valid"])

    @staticmethod
    def validate_schema(name, value):
        schema = json.loads((CONTRACTS / name).read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(value)

    @unittest.skipIf(Draft202012Validator is None, "jsonschema dev dependency unavailable")
    def test_versioned_replay_schema(self):
        self.validate_schema("replay-v3.schema.json", self.fixture())
