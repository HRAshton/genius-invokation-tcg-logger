import unittest
from pathlib import Path
from unittest.mock import patch

import cv2

from gil_replay.local_catalog import rgb_templates
from gil_replay.preview_roster import action_roster


from catalog_fixtures import require_snapshot_files


class ActionRosterTests(unittest.TestCase):
    def test_visible_action_portraits_without_deck(self):
        require_snapshot_files(self, "character_faces.npz")
        frame=cv2.cvtColor(cv2.imread(str(Path(__file__).parent/'fixtures/phone-fischl.png')),
                           cv2.COLOR_BGR2RGB)
        faces=rgb_templates('characters')
        self.assertEqual(action_roster(frame,faces),[2201,1401,1304])
        frame[232:308,439:489]=0
        self.assertIsNone(action_roster(frame,faces))

    def test_only_confirmed_defeated_slots_may_remain_unknown(self):
        import numpy as np
        from gil_replay import preview_roster
        frame=np.zeros((360,772,3),dtype=np.uint8)
        ranks=[dict(key=1101),None,dict(key=2301)]
        with patch('gil_replay.live_table.observe_active_slot',return_value=dict(slot=0)), \
             patch.object(preview_roster,'_rank',side_effect=ranks), \
             patch('gil_replay.phone_widgets.defeated',side_effect=[False,True,False]):
            self.assertEqual(action_roster(frame,{1:frame}),[1101,None,2301])
        with patch('gil_replay.live_table.observe_active_slot',return_value=dict(slot=0)), \
             patch.object(preview_roster,'_rank',side_effect=ranks), \
             patch('gil_replay.phone_widgets.defeated',return_value=False):
            self.assertIsNone(action_roster(frame,{1:frame}))
