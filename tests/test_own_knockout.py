import unittest
from pathlib import Path

import cv2
import numpy as np
from gil_replay.phone_screens import match_roster_art



class RecordedTests(unittest.TestCase):
    def test_defeated_slot_preserves_surviving_roster_binding(self):
        frame=cv2.cvtColor(cv2.imread(str(Path(__file__).parent/'fixtures/own-knockout.png')),cv2.COLOR_BGR2RGB)
        centers=(307,386,465)
        art=[frame[205:275,x-20:x+20].copy() for x in centers]
        art[0]=np.random.default_rng(3).integers(0,256,(70,40,3),dtype=np.uint8)
        assert match_roster_art(frame,art,centers)
        damaged=frame.copy()
        damaged[245:280,292:322]=0
        assert not match_roster_art(damaged,art,centers)
