import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay.action_ui import OpponentFieldStability, observe_action_controls

FIXTURES = Path(__file__).parent / "fixtures" / "video_actions"


def frame(name):
    return np.asarray(Image.open(FIXTURES / f"{name}.png").convert("RGB"))


class OpponentFieldStabilityTests(unittest.TestCase):
    def test_synthetic_blue_field_requires_adjacent_stable_samples(self):
        # Composite test only: the clean recorded local field is combined
        # with the recorded blue indicator and dim buttons from 7-after.
        rgb = frame("7-before").copy()
        waiting = frame("7-after")
        rgb[150:210, 35:91] = waiting[150:210, 35:91]
        rgb[289:330, 592:678] = waiting[289:330, 592:678]
        controls = observe_action_controls(rgb)
        self.assertEqual(controls[0].turn_hint, "opponent")
        self.assertEqual([c.state for c in controls[1:] if c.slot in (0, 1)], ["inactive", "inactive"])
        self.assertTrue(all(c.state == "inactive" for c in controls[1:]))
        gate = OpponentFieldStability(750)
        self.assertFalse(gate.push(0, rgb, controls))
        self.assertTrue(gate.push(250, rgb, controls))
        self.assertFalse(gate.push(250, rgb, controls))
        self.assertFalse(gate.push(500, rgb, controls))
        self.assertTrue(gate.push(750, rgb, controls))
        self.assertFalse(gate.push(1750, rgb, controls))
        self.assertTrue(gate.push(2000, rgb, controls))
        moving = rgb.copy()
        moving[30:160, 270:500] = 0
        self.assertFalse(gate.push(2250, moving, controls))
        self.assertFalse(gate.push(2500, rgb, controls))
        self.assertTrue(gate.push(2750, rgb, controls))
        gate.reset()
        self.assertFalse(gate.push(3000, rgb, controls))

    def test_known_animation_and_missing_ui_reset_candidate(self):
        rgb = frame("7-after")
        controls = observe_action_controls(rgb)
        gate = OpponentFieldStability()
        self.assertFalse(gate.push(0, rgb, controls))
        self.assertFalse(gate.push(250, rgb, controls, blocked=True))
        self.assertFalse(gate.push(500, rgb, controls))
        self.assertFalse(gate.push(750, rgb, ()))
        self.assertFalse(gate.push(1000, rgb, controls))
        transition = frame("2-85")
        self.assertFalse(gate.push(1250, transition, observe_action_controls(transition)))
