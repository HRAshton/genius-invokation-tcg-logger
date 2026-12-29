import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay.phone_enemy import observe


FIXTURES = Path(__file__).parent / "fixtures"


class PhoneEnemyTests(unittest.TestCase):
    def test_high_hp_npc_thirteen(self):
        frame = np.array(Image.open(FIXTURES / "phone-enemy-kenki-13.png").convert("RGB"))
        result = observe(frame)
        self.assertEqual(result["foe"], [1, 13, 2])
        self.assertEqual(result["enemy_target"], 1)
        frame[58:75, 348:369] = 0
        self.assertNotEqual(observe(frame)["foe"], [1, 13, 2])

    def test_high_hp_npc_sixteen(self):
        frame = np.array(Image.open(FIXTURES / "phone-enemy-kenki-16.png").convert("RGB"))
        result = observe(frame)
        self.assertEqual(result["foe"], [1, 16, 2])
        self.assertEqual(result["enemy_target"], 1)
        frame[58:75, 348:369] = 0
        self.assertNotEqual(observe(frame)["foe"], [1, 16, 2])

    def test_high_hp_npc_after_burst(self):
        frame = np.array(Image.open(FIXTURES / "phone-enemy-kenki-17.png").convert("RGB"))
        result = observe(frame)
        self.assertEqual(result["foe"], [2, 17, 3])
        self.assertEqual(result["enemy_target"], 0)
        frame[42:59, 348:369] = 0
        self.assertNotEqual(observe(frame)["foe"], [2, 17, 3])

    def test_high_hp_npc_active_badge(self):
        frame = np.array(Image.open(FIXTURES / "phone-enemy-kenki-19.png").convert("RGB"))
        result = observe(frame)
        self.assertEqual(result["foe"], [3, 19, 4])
        self.assertEqual(result["enemy_target"], 1)
        self.assertEqual(result["count"], 3)
        frame[58:75, 348:369] = 0
        self.assertNotEqual(observe(frame)["foe"], [3, 19, 4])

    def test_high_hp_npc_badges(self):
        frame = np.array(Image.open(FIXTURES / "phone-enemy-kenki.png").convert("RGB"))
        result = observe(frame)
        self.assertEqual(result["foe"], [6, 20, 6])
        self.assertEqual(result["enemy_target"], 0)
        frame[40:61, 346:371] = 0
        self.assertNotEqual(observe(frame)["foe"], [6, 20, 6])

    def test_three_cards_eleven(self):
        frame = np.asarray(Image.open(FIXTURES / "phone-enemy-three-eleven.png").convert("RGB"))
        for shift in (-1, 0, 1):
            shifted = np.roll(frame, shift, axis=1)
            result = observe(shifted)
            self.assertEqual(result["foe"], [10, 11, 10])
            self.assertEqual(result["enemy_target"], 0)
        masked = frame.copy()
        masked[30:85, 340:380] = 0
        self.assertNotEqual(observe(masked)["foe"], [10, 11, 10])

    def test_strong_middle_does_not_hide_flanks(self):
        frame = np.asarray(Image.open(FIXTURES / "phone-enemy-three-right.png").convert("RGB"))
        result = observe(frame)
        self.assertEqual(result["foe"], [3, 8, 6])
        self.assertEqual(result["enemy_target"], 2)

    def test_knockout_keeps_survivors_in_place(self):
        frame = np.array(Image.open(FIXTURES / "phone-enemy-ko.png").convert("RGB"))
        result = observe(frame)
        self.assertEqual(result["foe"], [2, 7])
        self.assertEqual(result["living_slots"], [0, 1])
        self.assertEqual(result["enemy_target"], 0)
        frame[67:118, 440:490] = 0
        self.assertNotIn("living_slots", observe(frame))

    def test_two_knockouts_different_portraits(self):
        frame = np.array(Image.open(FIXTURES / "phone-enemy-two-ko.png").convert("RGB"))
        result = observe(frame)
        self.assertEqual(result["foe"], [7])
        self.assertEqual(result["living_slots"], [1])
        self.assertEqual(result["enemy_target"], 0)

    def test_two_cards(self):
        frame = np.asarray(Image.open(FIXTURES / "phone-enemy-two.png").convert("RGB"))
        result = observe(frame)
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["foe"], [6, 6])
        self.assertEqual(result["enemy_target"], 0)

    def test_four_cards(self):
        frame = np.asarray(Image.open(FIXTURES / "phone-enemy-four.png").convert("RGB"))
        result = observe(frame)
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["foe"], [4, 6, 4, 6])
        self.assertEqual(result["enemy_target"], 0)





class PhoneEnemyRecordedTests(unittest.TestCase):
    def test_recorded_enemy_layout_matrix(self):
        cases=(
            ('phone-enemy-kenki-13.png',[1,13,2],1),
            ('phone-enemy-kenki-16.png',[1,16,2],1),
            ('phone-enemy-kenki-17.png',[2,17,3],0),
            ('phone-enemy-kenki-19.png',[3,19,4],1),
            ('phone-enemy-kenki.png',[6,20,6],0),
            ('phone-enemy-three-eleven.png',[10,11,10],0),
            ('phone-enemy-three-right.png',[3,8,6],2),
            ('phone-enemy-four.png',[4,6,4,6],0),
            ('phone-enemy-ko.png',[2,7],0),
            ('phone-enemy-two-ko.png',[7],0),
        )
        for name,hp,target in cases:
            with self.subTest(frame=name):
                frame=np.array(Image.open(FIXTURES/name).convert('RGB'))
                result=observe(frame)
                self.assertEqual(result['foe'],hp)
                self.assertEqual(result['enemy_target'],target)
                self.assertEqual(result['count'],len(hp))
        self.assertIsNone(observe(np.zeros((360,772,3),dtype=np.uint8))['count'])

    def test_kenki_fourteen_active(self):
        frame = np.array(Image.open(FIXTURES / 'phone-enemy-kenki-14.png').convert('RGB'))
        result = observe(frame)
        assert result['foe'] == [2, 14, 3]
        assert result['enemy_target'] == 1


    def test_oceanid_board_requires_header_portrait_and_badge(self):
        from gil_replay.phone_enemy import oceanid_reference, oceanid_observation
        frame = oceanid_reference().copy()
        result = observe(frame)
        assert result == dict(foe=[45], enemy_target=0, count=1,
                              barriers=[None], layout='oceanid_fury')
        for x,y,w,h in ((45,8,140,34),(358,55,55,3),(375,38,23,15)):
            altered = frame.copy()
            altered[y:y+h,x:x+w] = 0
            assert oceanid_observation(altered) is None
        frame[57:74,348:369] = 0
        result = oceanid_observation(frame)
        assert result is None or result['count'] is None


    def test_oceanid_second_live_frame_with_animated_portrait(self):
        from gil_replay.phone_enemy import oceanid_reference
        from pathlib import Path
        path=Path(__file__).resolve().parents[1]/'src/gil_replay/assets/phone/oceanid-board-alt.png'
        frame=np.array(Image.open(path).convert('RGB'))
        assert observe(frame)['foe'] == [45]


    def test_oceanid_unreadable_hp_keeps_verified_target(self):
        from pathlib import Path
        path=Path(__file__).resolve().parents[1]/'src/gil_replay/assets/phone/oceanid-board-36.png'
        frame=np.array(Image.open(path).convert('RGB'))
        result=observe(frame)
        assert result['layout']=='oceanid_fury'
        assert result['enemy_target']==0 and result['foe'] in ([None],[36])


    def test_oceanid_active_glow_and_forty_hp(self):
        import cv2
        from gil_replay.phone_enemy import oceanid_observation
        path = (Path(__file__).resolve().parents[1] /
                'src/gil_replay/assets/phone/oceanid-board-40.png')
        frame = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        assert oceanid_observation(frame)['foe'] == [40]
        frame[57:74,348:369] = 0
        result = oceanid_observation(frame)
        assert result is None or result['count'] is None


    def test_single_badge_requires_card_rims_and_keeps_unknown_hp(self):
        from unittest.mock import patch
        from gil_replay import phone_enemy as enemy
        blank=np.zeros((360,772,3),dtype=np.uint8)
        crop=np.array(Image.open(FIXTURES/'phone-enemy-single-unreadable-crop.png').convert('RGB'))
        card=np.zeros_like(blank)
        card[35:170,265:445]=crop
        three=np.array(Image.open(FIXTURES/'phone-enemy-kenki-13.png').convert('RGB'))
        def badge(gray,x):
            return dict(hp=None,target=True,barrier=None,confidence=.8) if x==358 else None
        with patch.object(enemy,'oceanid_observation',return_value=None), \
             patch.object(enemy,'four_geometry',return_value=False), \
             patch.object(enemy,'knockout',return_value=False), \
             patch.object(enemy,'slot',side_effect=badge), \
             patch.object(enemy,'single_badge_hp',return_value=None):
            assert enemy.observe(blank)['count'] is None
            assert enemy.observe(three)['count'] is None
            result=enemy.observe(card)
            assert result['layout']=='single_badge'
            assert result['foe']==[None] and result['enemy_target']==0


    def test_single_card_high_hp_uses_glyphs_and_rejects_missing_badge(self):
        for name,hp in [('phone-enemy-single-24-crop.png',24),
                        ('phone-enemy-single-pyro-23-crop.png',23)]:
            crop=np.array(Image.open(FIXTURES/name).convert('RGB'))
            frame=np.zeros((360,772,3),dtype=np.uint8)
            frame[35:170,265:445]=crop
            assert observe(frame)==dict(foe=[hp],enemy_target=0,count=1,barriers=[None],
                                        layout='single_badge')
            frame[57:74,348:369]=0
            result=observe(frame)
            assert result['foe']!=[hp] and result.get('enemy_target') is None


    def test_single_target_survives_unreadable_hp_and_shields_are_independent(self):
        from gil_replay import phone_enemy as enemy
        crop=np.array(Image.open(FIXTURES/'phone-enemy-single-unreadable-crop.png').convert('RGB'))
        frame=np.zeros((360,772,3),dtype=np.uint8)
        frame[35:170,265:445]=crop
        assert observe(frame)==dict(foe=[None],enemy_target=0,count=1,barriers=[None],
                                    layout='single_badge')
        frame[60:71,350:367]=0
        assert observe(frame)['foe']==[None] and observe(frame)['enemy_target']==0
        frame[57:74,348:369]=0
        assert observe(frame)['count'] is None
        for expected,template in enemy.templates()[1]+[(0,enemy.templates()[2][0])]:
            gray=np.zeros((360,772),dtype=np.uint8)
            h,w=template.shape
            gray[152-h//2:152+h//2+1,361-w//2:361+w//2+1]=template
            assert enemy.barrier_at(gray,358,152)==expected
        assert enemy.barrier_at(np.zeros((360,772),dtype=np.uint8),358,152) is None


if __name__ == "__main__":
    unittest.main()
