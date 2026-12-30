"""Transition announcements are distinct from current turn or Replay state."""
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay.action_ui import (
    ActionControl,
    classify_transition,
    observe_action_controls,
    observe_transition_band,
)
from gil_replay.spatial import frame_elements

ROOT = Path(__file__).parent / "fixtures"


def frame(name):
    return np.asarray(Image.open(ROOT / name).convert("RGB"))


class TransitionHintTests(unittest.TestCase):
    def test_recorded_announced_turn_can_differ_from_visible_hourglass(self):
        for name, announced, current in (
            ("2-85", "player", "opponent"),
            ("2-130", "opponent", "player"),
        ):
            with self.subTest(name=name):
                rgb = frame(f"video_actions/{name}.png")
                controls = observe_action_controls(rgb)
                hint = classify_transition(observe_transition_band(rgb), None, controls)
                self.assertIsNotNone(hint)
                self.assertEqual(hint.kind, "turn_announcement")
                self.assertEqual(hint.announced_side, announced)
                self.assertEqual(hint.current_side, current)
                self.assertEqual(hint.as_dict()["scope"], "visual_hint")

    def test_muted_requires_positive_phase_or_selection_context(self):
        rgb = frame("video_actions/2-205.png")
        band = observe_transition_band(rgb)
        self.assertEqual(band, "muted")
        self.assertEqual(classify_transition(band, None, ()).kind, "unknown_banner")
        self.assertEqual(classify_transition(band, "localized_phase_banner", ()).kind,
                         "unknown_banner")
        self.assertEqual(classify_transition(band, "action_phase", ()).kind,
                         "action_phase_banner")
        self.assertEqual(classify_transition(band, "end_phase", ()).kind, "end_phase_banner")
        selection = (ActionControl("selection_confirm", None, "active", (0., 0., 1., 1.)),)
        self.assertEqual(classify_transition(band, None, selection).kind, "selection_banner")
        self.assertEqual(classify_transition(band, "action_phase", selection).kind,
                         "unknown_banner")
        self.assertEqual(classify_transition("gold", None, selection).kind, "unknown_banner")
        self.assertIsNone(classify_transition(None, "action_phase", ()))

    def test_ambiguous_controls_do_not_override_observed_announcement(self):
        region = (0., 0., 1., 1.)
        controls = (
            ActionControl("turn_indicator", None, "active", region, "player"),
            ActionControl("turn_indicator", None, "active", region, "opponent"),
        )
        hint = classify_transition("blue", None, controls)
        self.assertIsNone(hint.current_side)
        self.assertEqual(hint.announced_side, "opponent")
        switching = (ActionControl("switch_confirm", None, "unknown", region),)
        hint = classify_transition("blue", None, switching)
        self.assertEqual(hint.kind, "unknown_banner")
        self.assertIsNone(hint.announced_side)

    def test_spatial_keeps_banner_identity_and_hint_separate(self):
        rgb = frame("video_actions/2-85.png")
        band = observe_transition_band(rgb)
        hint = classify_transition(band, None, observe_action_controls(rgb))
        geometry = frame_elements(
            rgb, phase=None, details={}, field_dice=None, presentation=None,
            roster=None, hand=None, tuning=None, banner=None,
            crop=(0, 0, 772, 360), zoom=None, source_size=(772, 360),
            controls=False, transition_band=band, transition_hint=hint,
        )
        element = geometry["elements"][0]
        self.assertEqual(element["kind"], "transition_band")
        self.assertEqual(element["identity"], "gold")
        self.assertEqual(element["transition_hint"]["announced_side"], "player")
        self.assertIsNone(geometry["phase"])
