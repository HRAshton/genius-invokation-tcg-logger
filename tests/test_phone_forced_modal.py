import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay.phone_enemy import observe as observe_enemy
from gil_replay.phone_widgets import forced_fatui_reference, forced_selection


class ForcedModalTests(unittest.TestCase):
    def test_recorded_two_knockouts(self):
        path=Path(__file__).parent/'fixtures'/'phone-forced-two-ko.png'
        frame=np.asarray(Image.open(path).convert('RGB'))
        self.assertEqual(forced_selection(frame),dict(living=[2],selected=2))
        enemy=observe_enemy(frame)
        self.assertEqual(enemy['foe'],[10,11])
        self.assertEqual(enemy['enemy_target'],0)

    def test_visible_fatui_selection_and_confirmation(self):
        frame=forced_fatui_reference().copy()
        self.assertEqual(forced_selection(frame),dict(living=[0,2],selected=2))
        frame[294:330,686:720]=0
        self.assertIsNone(forced_selection(frame))

    def test_missing_modal_or_selection_blocks(self):
        frame=forced_fatui_reference().copy()
        frame[48:253,159:300]=0
        self.assertIsNone(forced_selection(frame))
        frame=forced_fatui_reference().copy()
        frame[254:281,449:479]=0
        self.assertIsNone(forced_selection(frame))
