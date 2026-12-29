import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gil_replay.boundaries import BoundaryEvent
from gil_replay.cli import main
from gil_replay.journal import JournalError, recover_journal
from gil_replay.recorder import MatchRecorder


class JournalRecoveryTests(unittest.TestCase):
    def recorder(self, root, number=1):
        return MatchRecorder(
            output_directory=root, journal_path=root / "session.ndjson",
            session_id="recovery", match_number=number, observer_id="player",
            opponent_id="opponent", source="fixture.mkv", fps=4,
            boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0),
        )

    def test_recovers_complete_bundle_and_incomplete_prefix(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            recorder = self.recorder(root)
            recorder.record_action_banner({
                "at_ms": 500, "confidence": 0.95, "label": "floral_brush",
                "side": "left", "verified": True,
            })
            path = recorder.end(BoundaryEvent("match_ended", 1000, "source_ended", 1000))
            incomplete = self.recorder(root, 2)
            with incomplete.journal_path.open("ab") as stream:
                stream.write(b'{"record":')
            report = recover_journal(incomplete.journal_path)
            self.assertTrue(report["truncated_tail"])
            complete, partial = report["matches"]
            self.assertTrue(complete["publication_recorded"])
            self.assertEqual(complete["bundle"], json.loads(path.read_text(encoding="utf-8")))
            self.assertFalse(partial["complete"])
            self.assertNotIn("seal", partial["recovered_prefix"])
            self.assertNotIn("format", partial["recovered_prefix"])
            output = root / "recovery.json"
            self.assertEqual(main(["journal-recover", str(incomplete.journal_path),
                                   "--out", str(output)]), 0)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), report)

    def test_corrupt_complete_record_is_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            recorder = self.recorder(root)
            with recorder.journal_path.open("ab") as stream:
                stream.write(b"{bad json}\n")
            with self.assertRaisesRegex(JournalError, "Journal line"):
                recover_journal(recorder.journal_path)

    def test_legacy_journal_requires_full_header(self):
        with TemporaryDirectory() as temporary:
            journal = Path(temporary) / "legacy.ndjson"
            journal.write_text(json.dumps({"record": "match_started", "match_id": "old"}) + "\n",
                               encoding="utf-8")
            with self.assertRaisesRegex(JournalError, "legacy journal"):
                recover_journal(journal)
