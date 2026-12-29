import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay.preview_roster import scout_kenki_preview


class KenkiPreviewTest(unittest.TestCase):
    def test_exact_lineup_and_missing_portrait(self):
        path=Path(__file__).parent/'fixtures/encounter/kenki_preview.png'
        frame=np.asarray(Image.open(path).convert('RGB')).copy()
        self.assertEqual(scout_kenki_preview(frame),
                         ['kenki_escort','maguu_kenki_boss','kenki_escort'])
        frame[110:212,359:413]=0
        self.assertIsNone(scout_kenki_preview(frame))
