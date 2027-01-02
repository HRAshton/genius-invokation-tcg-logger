import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from gil_replay.field_stream import observe_field_sequence
from gil_replay.phone_enemy import observe_sequence
from gil_replay.spatial import phone_field_elements


class FieldSequenceTests(unittest.TestCase):
    def test_spatial_uses_corroborated_facts(self):
        frame = np.zeros((360, 772, 3), dtype=np.uint8)

        def last_frame(_frame, *, include_spatial=False, **_geometry):
            field = dict(schema="gil.field.v2", verified=True, roster=["a", "b", "c"],
                         active_slot=0, active_id="a", status=None, unknown={},
                         dice=dict(verified=True, slots=["pyro"]), enemy={})
            if include_spatial:
                field["spatial"] = phone_field_elements(field, (307, 386, 465))
            return field

        with (patch("gil_replay.field_stream.observe_field", side_effect=last_frame),
              patch("gil_replay.field_stream.observe_phone_dice_sequence",
                    return_value=dict(verified=False, slots=["?"])),
              patch("gil_replay.phone_enemy.observe_sequence", return_value={}),
              patch("gil_replay.field_stream.observe_active_slot", side_effect=[{"slot": 0}] * 2),
              patch("gil_replay.field_stream.s.match_roster_art", side_effect=[True, False])):
            result = observe_field_sequence([frame, frame], include_spatial=True)
        self.assertFalse(result["verified"])
        self.assertEqual(result["spatial"]["elements"], [])

    def test_enemy_hp_disagreement_is_unknown_per_slot(self):
        a = dict(foe=[10, 11], count=2, living_slots=[0, 1], enemy_target=0,
                 barriers=[None, None])
        b = dict(a, foe=[12, 11], enemy_target=1)
        with patch("gil_replay.phone_enemy.observe", side_effect=[a, b]):
            result = observe_sequence([object(), object()])
        self.assertEqual(result["foe"], [None, 11])
        self.assertIsNone(result["enemy_target"])

    def test_enemy_slot_change_does_not_mix_hp(self):
        a = dict(foe=[10, 11], count=2, living_slots=[0, 1])
        b = dict(a, living_slots=[1, 2])
        with patch("gil_replay.phone_enemy.observe", side_effect=[a, b]):
            self.assertIsNone(observe_sequence([object(), object()])["count"])

    def test_recorded_enemy_agreement(self):
        path = Path(__file__).parent / "fixtures" / "phone-forced-two-ko.png"
        frame = np.asarray(Image.open(path).convert("RGB"))
        self.assertEqual(observe_sequence([frame, frame])["foe"], [10, 11])

    def test_single_frame_is_not_sequence_evidence(self):
        frame = np.zeros((360, 772, 3), dtype=np.uint8)
        self.assertFalse(observe_field_sequence([frame])["verified"])
