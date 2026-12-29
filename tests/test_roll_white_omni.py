import unittest
from pathlib import Path

import cv2
import numpy as np

from gil_replay.dice_vision import read_faces



class RecordedTests(unittest.TestCase):
    def test_white_omni_in_recorded_roll(self):
        frame = cv2.imread(str(Path(__file__).parent / 'fixtures/encounter/roll_white_omni.png'))
        rgb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (960, 444))
        assert read_faces(rgb) == ['omni', 'pyro', 'cryo', 'cryo', 'omni', 'pyro', 'cryo', 'dendro']


    def test_dark_frame_is_unknown(self):
        assert read_faces(np.zeros((444, 960, 3), dtype=np.uint8)) == ['?'] * 8
