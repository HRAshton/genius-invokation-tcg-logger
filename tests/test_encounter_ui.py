import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay.encounter_ui import classify, observe

ROOT=Path(__file__).parent/'fixtures'/'encounter'
def image(name):
    return np.asarray(Image.open(ROOT/(name+'.png')).convert('RGB'))

class EncounterTests(unittest.TestCase):
    def test_screens(self):
        for file,screen in [('encounter-dialogue20','dialogue'),
          ('encounter-dialogue-options20','dialogue_options'),('encounter-friendly20','friendly'),
          ('encounter-team20','opponent_team'),('deck-selector20','deck_selector'),
          ('deck-cards20','deck_cards'),('deck-team-120','deck_team'),
          ('deck-invalid20','invalid_deck')]:
            with self.subTest(file=file):
                self.assertEqual(classify(image(file))['screen'],screen)
    def test_profiles(self):
        f=image('encounter-dialogue-options20')
        self.assertEqual(len(observe(f)['controls']),3)
        self.assertNotIn('cards',observe(f,profile='minimal'))
        self.assertTrue(observe(f)['controls'][0]['label'])
        with self.assertRaises(ValueError):
            observe(f,sections=['invalid'])
    def test_unknown(self):
        self.assertIsNone(classify(np.zeros((360,772,3),np.uint8))['screen'])
        self.assertIsNone(classify(None)['screen'])
    def test_missing_catalog(self):
        self.assertEqual(observe(image('deck-cards20'))['cards_unknown'],'references_required')
    def test_dialogue_options_after_resampling(self):
        import cv2
        original=image('encounter-dialogue-options20')
        small=cv2.resize(original,(640,298),interpolation=cv2.INTER_AREA)
        restored=cv2.resize(small,(772,360),interpolation=cv2.INTER_AREA)
        self.assertEqual(classify(restored)['screen'],'dialogue_options')
        plain=image('encounter-dialogue20')
        small=cv2.resize(plain,(640,298),interpolation=cv2.INTER_AREA)
        restored=cv2.resize(small,(772,360),interpolation=cv2.INTER_AREA)
        self.assertEqual(classify(restored)['screen'],'dialogue')
