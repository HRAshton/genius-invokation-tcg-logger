import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from gil_replay.local_catalog import rgb_templates
from gil_replay.preview_roster import selection_roster, selection_detail, selected_slot


from catalog_fixtures import require_snapshot_files


class CatalogSelectionTest(unittest.TestCase):
    def test_live_roster_and_occluded_portrait(self):
        require_snapshot_files(self, "character_faces.npz")
        path=Path(__file__).parent/'fixtures/encounter/selection_rhodeia.png'
        frame=np.asarray(Image.open(path).convert('RGB')).copy()
        faces={int(k):v for k,v in rgb_templates('characters').items()}
        self.assertEqual(selection_roster(frame,faces),[2201,1401,1304])
        frame[232:304,360:410]=0
        self.assertIsNone(selection_roster(frame,faces))

    def test_detail_and_mark(self):
        root=Path(__file__).parent/'fixtures/encounter'
        frame=np.asarray(Image.open(root/'selection_detail.png').convert('RGB')).copy()
        self.assertTrue(selection_detail(frame))
        self.assertEqual(selected_slot(frame),0)
        frame[90:281,163:306]=0
        self.assertFalse(selection_detail(frame))
