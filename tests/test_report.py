import tempfile
import unittest
from pathlib import Path

from gil_replay.report import build_report, timeline_times


class ReportTests(unittest.TestCase):
    def test_timeline_times_collects_segments_and_events(self) -> None:
        timeline = {
            "segments": [{"start": 1.0, "end": 2.0}],
            "events": [{"at": 1.5}],
        }
        self.assertEqual(timeline_times(timeline), [1.5, 1.0, 2.0])

    def test_report_escapes_annotation_values(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "report.html"
            build_report(
                destination,
                {"source_name": "sample.mkv"},
                {
                    "segments": [],
                    "events": [{"at": 1, "kind": "<script>", "value": "x"}],
                },
                [],
                redacted=True,
            )
            content = destination.read_text(encoding="utf-8")
            self.assertIn("&lt;script&gt;", content)
            self.assertNotIn("<script>", content)
            self.assertIn("Player-identifying regions are masked", content)


if __name__ == "__main__":
    unittest.main()
