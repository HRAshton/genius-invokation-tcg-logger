import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from gil_replay.action_ui import observe_action_controls, observe_turn_hint
from gil_replay.spatial import frame_elements

FIXTURES = Path(__file__).parent / "fixtures" / "video_actions"


def frame(name):
    return np.asarray(Image.open(FIXTURES / f"{name}.png").convert("RGB"))


class ActionUITests(unittest.TestCase):
    def test_blue_hourglass_and_neutral_indicator(self):
        for name in ("2-85", "7-after"):
            with self.subTest(name=name):
                self.assertEqual(observe_turn_hint(frame(name)), "opponent")
        self.assertIsNone(observe_turn_hint(frame("4-before")))
        self.assertIsNone(observe_turn_hint(np.zeros((360, 772, 3), dtype=np.uint8)))

    def test_active_and_inactive_skill_appearance(self):
        for name, turn, state in (
            ("7-before", "player", "active"),
            ("7-after", "opponent", "inactive"),
        ):
            with self.subTest(name=name):
                controls = observe_action_controls(frame(name))
                self.assertEqual(controls[0].turn_hint, turn)
                self.assertEqual(
                    [(c.slot, c.state) for c in controls if c.kind == "skill_button"],
                    [(0, state), (1, state)],
                )

    def test_occluded_and_unbound_rows_abstain(self):
        hidden = frame("7-before").copy()
        hidden[289:330, 592:633] = 0
        controls = observe_action_controls(hidden)
        self.assertFalse(any(c.kind == "skill_button" for c in controls))
        self.assertEqual(observe_action_controls(np.zeros_like(hidden)), ())
        with patch("gil_replay.action_ui.widgets.character_detail_panel", return_value=True):
            self.assertEqual(observe_action_controls(frame("7-before")), ())

    def test_spatial_preserves_visual_state_and_turn_hint(self):
        rgb = frame("7-after")
        controls = observe_action_controls(rgb)
        geometry = frame_elements(
            rgb, phase=None, details={}, field_dice=None, presentation=None,
            roster=None, hand=None, tuning=None, banner=None,
            crop=(0, 0, 772, 360), zoom=None, source_size=(772, 360),
            controls=False, action_controls=controls,
        )
        self.assertEqual(geometry["elements"][0]["side"], "opponent")
        self.assertEqual(geometry["elements"][1]["state"], "inactive")
        self.assertEqual(geometry["elements"][1]["source_box"], [592, 289, 633, 330])
