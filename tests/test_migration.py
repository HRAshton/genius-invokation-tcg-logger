import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay import card_vision as c
from gil_replay import phone_screens as s
from gil_replay import phone_widgets as w
from gil_replay.deck_vision import read_count
from gil_replay.field_objects import Zone, observe_zones, stable_observations
from gil_replay.field_stream import observe_field, transition

ROOT=Path(__file__).parent/"fixtures"/"migration"
def frame(name):
    return np.asarray(Image.open(ROOT/(name+".png")).convert("RGB"))

class MigrationTests(unittest.TestCase):
    def test_screen_regions(self):
        self.assertTrue(s.reference_visible(frame("prebattle20"),"prebattle20"))
        self.assertTrue(s.reference_visible(frame("hand-opening20"),"hand-open14"))
        self.assertEqual(s.selection(frame("selection-new20"))["living_slots"],[0,1,2])
        self.assertIsNotNone(s.selection(frame("selection-opening-field")))
        self.assertFalse(s.reference_visible(frame("legacy-action"),"prebattle20"))

    def test_legacy_widgets(self):
        image=frame("legacy-action")
        self.assertTrue(w.turn_indicator(image))
        self.assertEqual(w.skill_row(image),0)
        self.assertFalse(w.tuning_prompt(image))
        self.assertTrue(w.victory(frame("victory20"),frame("victory20")))
        self.assertFalse(w.victory(image,frame("victory20")))

    def test_aura_and_unknown(self):
        self.assertEqual(w.cryo_auras(frame("encounter-cryo-aura20")),
                         dict(slots=["C","C",None],active=0))
        self.assertIsNone(w.cryo_auras(frame("encounter-mona-serious20"))["active"])
        self.assertIsNone(w.hp(np.zeros((60,60),np.uint8),30,30))
        self.assertFalse(observe_field(np.zeros((10,10,3),np.uint8))["verified"])

    def test_hand_and_editor(self):
        self.assertEqual(len(c.expanded_boxes(frame("hand-seven20"))),7)
        self.assertEqual(read_count(frame("deck-cards20"),251),1)
        self.assertEqual(read_count(frame("deck-cards20"),98),2)
        self.assertIsNone(read_count(np.zeros((360,772,3),np.uint8),98))

    def test_transition_requires_bound_endpoints(self):
        empty=observe_field(frame("legacy-action"))
        self.assertFalse(transition(empty,empty)["verified"])
        self.assertEqual(stable_observations({"hp":3},{"hp":2},["hp"]),{"hp":None})

    def test_zones_require_reference(self):
        image=frame("legacy-action")
        z=Zone("ours","summon",(10,10,20,20))
        self.assertEqual(observe_zones(image,[z])[0]["state"],"unknown")

if __name__=="__main__":
    unittest.main()

