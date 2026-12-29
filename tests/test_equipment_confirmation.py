import unittest
from pathlib import Path

import cv2

from gil_replay.phone_screens import equipment_confirmation


class EquipmentConfirmationTests(unittest.TestCase):
    def test_known_equip_dialog_requires_selected_target(self):
        ref=cv2.cvtColor(cv2.imread(str(Path(__file__).parent/'fixtures/equipment-confirm-reference.png')),cv2.COLOR_BGR2RGB)
        self.assertTrue(equipment_confirmation(ref,ref,0))
        self.assertFalse(equipment_confirmation(ref,ref,1))
        broken=ref.copy()
        broken[294:317,322:448]=0
        self.assertFalse(equipment_confirmation(broken,ref,0))
