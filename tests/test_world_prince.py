import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from gil_replay.encounter_ui import (classify, world_prince, prince_dialogue,
                                     prince_options, tavern_kenki)


class WorldPrinceTest(unittest.TestCase):
    def test_prompt_and_missing_anchor(self):
        path=Path(__file__).parent/'fixtures/encounter/world_prince.png'
        frame=np.asarray(Image.open(path).convert('RGB')).copy()
        self.assertTrue(world_prince(frame))
        self.assertEqual(classify(frame)['screen'],'world_prince')
        frame[166:194,510:594]=0
        self.assertFalse(world_prince(frame))

    def test_dialogue_auto_button(self):
        path=Path(__file__).parent/'fixtures/encounter/prince_dialogue.png'
        frame=np.asarray(Image.open(path).convert('RGB')).copy()
        self.assertTrue(prince_dialogue(frame))
        self.assertEqual(classify(frame)['screen'],'prince_dialogue')
        frame[10:30,80:129]=0
        self.assertFalse(prince_dialogue(frame))

    def test_tavern_option(self):
        path=Path(__file__).parent/'fixtures/encounter/prince_options.png'
        frame=np.asarray(Image.open(path).convert('RGB')).copy()
        self.assertTrue(prince_options(frame))
        self.assertEqual(classify(frame)['screen'],'prince_options')
        frame[131:158,472:680]=0
        self.assertFalse(prince_options(frame))

    def test_kenki_card(self):
        path=Path(__file__).parent/'fixtures/encounter/tavern_kenki.png'
        frame=np.asarray(Image.open(path).convert('RGB')).copy()
        self.assertTrue(tavern_kenki(frame))
        self.assertEqual(classify(frame)['screen'],'tavern_kenki')
        frame[311:338,465:685]=0
        self.assertFalse(tavern_kenki(frame))
