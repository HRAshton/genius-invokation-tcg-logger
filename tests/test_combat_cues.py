"""Synthetic combat cue calibration, binding and episode tests."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay.combat_cue_profile import CombatCueProfileError, load_combat_cue_profile
from gil_replay.combat_cues import CombatCueEpisodes, observe_combat_cues


class CombatCueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.frame = np.random.default_rng(21).integers(0, 256, (360, 772, 3), dtype=np.uint8)
        self.path = self.root / "cues.json"
        anchors = []
        for i, x in enumerate((10, 40, 70, 100, 130)):
            Image.fromarray(self.frame[10:30, x:x+20]).save(self.root / f"ref{i}.png")
            anchors.append({"box": [x, 10, 20, 20], "image": f"ref{i}.png"})
        self.data = {"schema": "gil.combat-calibration.v1", "cues": [{
            "id": "number_3", "kind": "damage_number", "value": 3, **anchors[0],
            "target": {"side": "opponent", "slot": 1, "anchors": anchors[1:3]},
            "source": {"side": "player", "slot": 0, "anchors": anchors[3:5]},
        }]}

    def load(self):
        self.path.write_text(json.dumps(self.data), encoding="utf8")
        return load_combat_cue_profile(self.path)

    def test_observation_requires_independent_binding_anchors(self):
        specs = self.load()
        cue, = observe_combat_cues(self.frame, specs)
        self.assertEqual((cue.value, cue.target, cue.source), (3, ("opponent", 1), ("player", 0)))
        self.frame[10:30, 40:60] = 0
        cue, = observe_combat_cues(self.frame, specs)
        self.assertIsNone(cue.target)
        self.assertEqual(cue.source, ("player", 0))
        self.frame[10:30, 10:30] = 0
        self.assertEqual(observe_combat_cues(self.frame, specs), ())

    def test_episodes_dedup_and_do_not_promote_unstable_bindings(self):
        specs = self.load()
        tracker = CombatCueEpisodes(max_gap_ms=500, release_ms=750)
        first = observe_combat_cues(self.frame, specs)
        self.assertEqual(tracker.push(0, first), ())
        self.frame[10:30, 40:60] = 0
        second = observe_combat_cues(self.frame, specs)
        episode, = tracker.push(250, second)
        self.assertIsNone(episode.observation.target)
        self.assertEqual(tracker.push(500, second), ())
        self.assertEqual(tracker.push(750, ()), ())
        self.assertEqual(tracker.push(1000, ()), ())
        self.assertEqual(tracker.push(1500, second), ())
        self.assertEqual(len(tracker.push(1750, second)), 1)
        with self.assertRaises(ValueError):
            tracker.push(1750, second)

    def test_ambiguous_same_box_templates_abstain(self):
        self.data["cues"].append({"id": "number_4", "kind": "damage_number", "value": 4,
                                  "box": [10, 10, 20, 20], "image": "ref0.png"})
        self.assertEqual(observe_combat_cues(self.frame, self.load()), ())

    def test_profile_rejects_overlap_and_untrusted_paths(self):
        row = self.data["cues"][0]
        row["target"]["anchors"][0] = {"box": [10, 10, 20, 20], "image": "ref0.png"}
        with self.assertRaises(CombatCueProfileError):
            self.load()
        row.pop("target")
        row["image"] = "../ref0.png"
        with self.assertRaises(CombatCueProfileError):
            self.load()
        row["image"] = "ref0.png"
        row["value"] = True
        with self.assertRaises(CombatCueProfileError):
            self.load()

    def test_rejects_duplicate_ids_and_invalid_frame(self):
        specs = self.load()
        self.assertEqual(observe_combat_cues(self.frame[:20], specs), ())
        self.data["cues"].append(self.data["cues"][0])
        with self.assertRaises(CombatCueProfileError):
            self.load()
