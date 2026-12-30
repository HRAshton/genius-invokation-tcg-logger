import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from gil_replay.analysis import FrameAnalysis
from gil_replay.boundaries import BoundaryEvent
from gil_replay.character_tracking import CharacterFact
from gil_replay.detail_panels import PanelObservation, PanelTarget
from gil_replay.ledger import verify_bundle
from gil_replay.observation_pipeline import ExtendedFrame
from gil_replay.observation_trace import TraceWriter, read_trace, state_diff
from gil_replay.recorder import MatchRecorder
from gil_replay.stream import BoundaryConfig, run_stream_logger


def frame(at, panel=None, phase="action_phase", facts=()):
    return FrameAnalysis(at_ms=at, presence={"score": 1}, phase=phase, phase_score=1,
                         details={}, character_state=facts, extended=ExtendedFrame(panel=panel))


class TraceTests(unittest.TestCase):
    def test_roster_reset_clears_only_affected_identity_and_votes(self):
        stream = io.StringIO()
        trace = TraceWriter(stream, "m", side_by_actor={"us": "player", "them": "opponent"})

        def identify(seq, actor, identity):
            trace.ledger_event(dict(seq=seq, at_ms=seq * 100, kind="character_identified",
                                    actor=actor, evidence=[],
                                    payload=dict(slot=0, character_id=identity)), {}, {})

        identify(0, "us", "a")
        identify(1, "them", "b")
        trace.roster_vote(("player", 0), "p", {"entity_id": "a"})
        trace.roster_vote(("opponent", 0), "o", {"entity_id": "b"})
        trace.roster_vote(("opponent", 1), "q", {"entity_id": "c"})
        trace.ledger_event(dict(seq=2, at_ms=200, kind="character_roster_reset", actor="them",
                                evidence=[], payload={}), {}, {})
        self.assertEqual(set(trace._roster_votes), {("player", 0)})
        identify(3, "them", "d")
        identify(4, "us", "e")
        records = [json.loads(line) for line in stream.getvalue().splitlines()]
        revisions = [r for r in records if r["kind"] == "event_revision"]
        self.assertEqual([r["event_id"] for r in revisions], ["m/event-0"])

    def test_event_context_links_only_persisted_observations(self):
        stream = io.StringIO()
        trace = TraceWriter(stream, "m")
        trace.ledger_observation({"id": "obs-0000", "at_ms": 100, "kind": "detail_panel",
                                  "detector": "panel", "value": {}})
        trace.ledger_event({"seq": 0, "at_ms": 200, "kind": "character_state_observed",
                            "evidence": [], "payload": {"context_observations": ["obs-0000", "missing"]}},
                           {}, {})
        records = [json.loads(line) for line in stream.getvalue().splitlines()]
        observation = next(r for r in records if r["kind"] == "ledger_observation")
        decision = next(r for r in records if r["kind"] == "decision")
        self.assertEqual(decision["context_refs"], [observation["id"]])

    def test_ui_views_reopen_change_target_and_censor(self):
        stream = io.StringIO()
        trace = TraceWriter(stream, "match")
        a = PanelObservation("character", PanelTarget("player", "character", 0))
        b = PanelObservation("character", PanelTarget("player", "character", 1))
        board = tuple(CharacterFact(side, slot, "hp", 5)
                      for side in ("player", "opponent") for slot in range(3))
        for at, panel in ((0, a), (250, a), (500, b), (750, b),
                          (1000, None), (1250, None), (1500, a), (1750, a)):
            trace.frame(frame(at, panel, facts=board if panel is None else ()))
        trace.close(1750)
        records = [json.loads(line) for line in stream.getvalue().splitlines()]
        views = [r for r in records if r["kind"] == "ui_detected"
                 and r["value"]["type"] == "character"]
        self.assertEqual(len(views), 3)
        self.assertEqual(len({v["id"] for v in views}), 3)
        self.assertEqual(sum(r["kind"] == "ui_superseded" for r in records), 1)
        self.assertEqual(sum(r["kind"] == "ui_closed" for r in records), 1)
        self.assertTrue(any(r["kind"] == "ui_censored" for r in records))

    def test_gap_and_conflict_do_not_invent_closure(self):
        stream = io.StringIO()
        trace = TraceWriter(stream, "m", max_gap_ms=750)
        panel = PanelObservation("support")
        trace.frame(frame(0, panel))
        trace.frame(frame(250, panel))
        trace.frame(frame(2000, None, phase=None,
                          facts=(CharacterFact("player", 0, "hp", 5),
                                 CharacterFact("player", 0, "hp", 6))))
        trace.close(2000)
        records = [json.loads(line) for line in stream.getvalue().splitlines()]
        kinds = [r["kind"] for r in records]
        self.assertIn("observation_gap", kinds)
        self.assertIn("recognition_conflict", kinds)
        self.assertNotIn("ui_closed", kinds)

    def test_repeated_samples_are_bounded_and_panel_loss_is_not_closure(self):
        stream = io.StringIO()
        trace = TraceWriter(stream, "m")
        panel = PanelObservation("support")
        for index in range(1000):
            trace.frame(frame(index * 250, panel if index < 2 else None))
        trace.close(250000)
        records = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertLess(len(records), 20)
        self.assertFalse(any(r["kind"] == "ui_closed" for r in records))

    def test_identity_correction_links_original_event(self):
        stream = io.StringIO()
        trace = TraceWriter(stream, "m")
        for seq, identity in enumerate(("10", "11", "12")):
            event = dict(seq=seq, at_ms=seq * 100, kind="character_identified",
                         actor="player", evidence=[],
                         payload={"slot": 0, "character_id": identity})
            trace.ledger_event(event, {}, {})
        revisions = [json.loads(line) for line in stream.getvalue().splitlines()
                     if json.loads(line)["kind"] == "event_revision"]
        self.assertEqual([r["event_id"] for r in revisions], ["m/event-0", "m/event-1"])

    def test_trace_does_not_change_replay_and_filters_partial_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundles = []
            for level in ("normal", "detailed", "debug"):
                rec = MatchRecorder(
                    output_directory=root, journal_path=root / f"{level}.ndjson",
                    session_id="s", match_number=1, match_id=level, observer_id="us",
                    opponent_id="them", source="synthetic", fps=4, trace_level=level,
                    boundary=BoundaryEvent("match_started", 0, "tcg_field_stable", 0))
                facts = (CharacterFact("player", 0, "hp", 6),)
                for at in (0, 250, 500):
                    rec.trace_frame(frame(at, facts=facts))
                    rec.record_character_state(at, facts)
                path = rec.end(BoundaryEvent("match_ended", 750, "source_ended", 750))
                bundle = json.loads(path.read_text(encoding="utf8"))
                self.assertTrue(verify_bundle(bundle)["valid"])
                bundles.append((bundle["events"], bundle["final_state"]["players"]))
                if level != "normal":
                    records = list(read_trace(rec.trace_path))
                    self.assertEqual(any(r["kind"] == "diagnostic" for r in records),
                                     level == "debug")
                    self.assertTrue(any(r["kind"] == "state_update" for r in records))
                    self.assertTrue(any(r["kind"] == "ledger_observation" and
                                        r["same_frame_refs"] for r in records))
                    with rec.trace_path.open("a", encoding="utf8") as stream:
                        stream.write('{"incomplete":')
                    self.assertEqual(len(list(read_trace(rec.trace_path))), len(records))
                    self.assertTrue(all(r["kind"] == "state_update" for r in
                                        read_trace(rec.trace_path, kinds={"state_update"})))
            # Match IDs differ in state metadata, but player state is identical.
            self.assertEqual(bundles[0], bundles[1])
            self.assertEqual(bundles[0], bundles[2])

    def test_unknown_is_distinct_from_zero_and_revision_is_append_only(self):
        changes = list(state_diff({"hp": None}, {"hp": 0}))
        self.assertEqual(changes[0]["change"], "knowledge")
        stream = io.StringIO()
        trace = TraceWriter(stream, "m")
        trace.revision(2, 100, {"id": None}, {"id": 42}, reason="panel_match", evidence=["o"])
        trace.revision(2, 200, {"id": 42}, {"id": 43}, reason="correction", evidence=["p"])
        records = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([r["event_id"] for r in records if r["kind"] == "event_revision"],
                         ["m/event-2", "m/event-2"])

    def test_real_frame_analysis_streams_trace(self):
        fixture = Path(__file__).parent / "fixtures" / "video_actions" / "7-before.png"
        with Image.open(fixture) as image:
            pixels = np.asarray(image.convert("RGB"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outputs = []
            for level in ("normal", "detailed"):
                def frames():
                    return iter((at, pixels) for at in (0, 250, 500))

                with patch("gil_replay.stream.iter_stream_frames", return_value=frames()):
                    result = run_stream_logger(
                        "synthetic", root / level, match_id="same", trace_level=level,
                        proof_reports=False, boundary_config=BoundaryConfig(enter_score=0, enter_ms=0))
                outputs.append(json.loads(Path(result["matches"][0]).read_text(encoding="utf8")))
                if level == "detailed":
                    records = list(read_trace(Path(result["trace_logs"][0])))
                    self.assertTrue(any(r["kind"] == "observation" for r in records))
            self.assertEqual(outputs[0]["events"], outputs[1]["events"])
            self.assertEqual(outputs[0]["final_state"], outputs[1]["final_state"])
