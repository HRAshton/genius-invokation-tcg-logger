import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from gil_replay import phone_widgets as widgets
from gil_replay.action_ui import (
    _matched_appearance,
    observe_action_controls,
    observe_transition_band,
    observe_turn_hint,
)
from gil_replay.spatial import frame_elements

FIXTURES = Path(__file__).parent / "fixtures" / "video_actions"


def frame(name):
    return np.asarray(Image.open(FIXTURES / f"{name}.png").convert("RGB"))


class ActionUITests(unittest.TestCase):
    def test_blue_hourglass_and_neutral_indicator(self):
        for name in ("2-85", "7-after"):
            with self.subTest(name=name):
                self.assertEqual(observe_turn_hint(frame(name)), "opponent")
        self.assertIsNone(observe_turn_hint(frame("4-before")))
        self.assertIsNone(observe_turn_hint(np.zeros((360, 772, 3), dtype=np.uint8)))

    def test_active_and_inactive_skill_appearance(self):
        for name, turn, state in (
            ("7-before", "player", "active"),
            ("7-after", "opponent", "inactive"),
        ):
            with self.subTest(name=name):
                controls = observe_action_controls(frame(name))
                self.assertEqual(controls[0].turn_hint, turn)
                self.assertEqual(
                    [(c.slot, c.state) for c in controls if c.kind == "skill_button" and c.slot in (0, 1)],
                    [(0, state), (1, state)],
                )

    def test_russian_three_and_four_button_rows(self):
        root = FIXTURES.parent
        for name, expected in (
            ("phone-fischl", ["active", "active", "inactive"]),
            ("phone-rhodeia", ["active", "active", "inactive", "inactive"]),
        ):
            with self.subTest(name=name):
                rgb = np.asarray(Image.open(root / f"{name}.png").convert("RGB"))
                controls = [c for c in observe_action_controls(rgb) if c.kind == "skill_button"]
                self.assertEqual([c.slot for c in controls], list(range(len(expected))))
                self.assertEqual([c.state for c in controls], expected)

    def test_recorded_charged_fourth_button_and_mixed_rows(self):
        for name, expected in (
            ("phone-enemy-kenki-19", ["active", "active", "inactive", "active"]),
            ("phone-enemy-kenki-13", ["active", "inactive", "inactive"]),
            ("phone-enemy-two", ["active", "inactive", "inactive", "inactive"]),
        ):
            with self.subTest(name=name):
                rgb = np.asarray(Image.open(FIXTURES.parent / f"{name}.png").convert("RGB"))
                controls = [c for c in observe_action_controls(rgb) if c.kind == "skill_button"]
                self.assertEqual([c.slot for c in controls], list(range(len(expected))))
                self.assertEqual([c.state for c in controls], expected)

    def test_synthetic_active_remaining_positions(self):
        # The charged icon is a real recorded crop. Its relocation is
        # synthetic and tests position independence, not real gameplay.
        charged = np.asarray(Image.open(
            FIXTURES.parent / "phone-enemy-kenki-19.png"
        ).convert("RGB"))[289:330, 682:723]
        for name, slot, center, expected in (
            ("phone-fischl", 2, 702, ["active", "active", "active"]),
            ("phone-rhodeia", 2, 657, ["active", "active", "active", "inactive"]),
        ):
            with self.subTest(name=name, slot=slot):
                rgb = np.asarray(Image.open(FIXTURES.parent / f"{name}.png").convert("RGB")).copy()
                rgb[289:330, center-20:center+21] = charged
                controls = [c for c in observe_action_controls(rgb) if c.kind == "skill_button"]
                self.assertEqual([c.slot for c in controls], list(range(len(expected))))
                self.assertEqual([c.state for c in controls], expected)

    def test_masked_four_button_row_never_renumbers_visible_controls(self):
        rgb = np.asarray(Image.open(FIXTURES.parent / "phone-rhodeia.png").convert("RGB"))
        for shade in (0, 120):
            with self.subTest(shade=shade):
                masked = rgb.copy()
                masked[289:330, 547:588] = shade
                self.assertFalse(any(c.kind == "skill_button" for c in observe_action_controls(masked)))
        masked = rgb.copy()
        masked[289:330, 682:723] = 0
        controls = [c for c in observe_action_controls(masked) if c.kind == "skill_button"]
        self.assertEqual([(c.slot, c.state) for c in controls],
                         [(0, "active"), (1, "active"), (2, "inactive")])

    def test_selection_confirm_icon_and_context(self):
        rgb = np.asarray(Image.open(
            FIXTURES.parent / "migration" / "selection-new20.png"
        ).convert("RGB"))
        controls = observe_action_controls(rgb)
        self.assertEqual([(c.kind, c.state) for c in controls], [("selection_confirm", "active")])
        masked = rgb.copy()
        masked[294:330, 686:720] = 0
        self.assertFalse(any(c.kind == "selection_confirm" for c in observe_action_controls(masked)))

    def test_template_appearance_distinguishes_dim_unknown_and_missing(self):
        ref = widgets.template("confirm")
        self.assertIsNotNone(ref)
        for scale, expected in ((1.0, "active"), (.5, "inactive"), (.76, "unknown")):
            with self.subTest(scale=scale):
                gray = np.zeros((360, 772), dtype=np.uint8)
                h, w = ref.shape
                gray[294:294+h, 686:686+w] = (ref * scale).astype(np.uint8)
                self.assertEqual(
                    _matched_appearance(gray, "confirm", (686, 294, 720, 330), .90),
                    expected,
                )
        blank = np.zeros((360, 772), dtype=np.uint8)
        self.assertIsNone(_matched_appearance(blank, "confirm", (686, 294, 720, 330), .90))

    def test_synthetic_dim_selection_confirm_requires_context(self):
        rgb = np.asarray(Image.open(
            FIXTURES.parent / "migration" / "selection-new20.png"
        ).convert("RGB")).copy()
        # Synthetic dim version of the exact existing icon template.
        ref = widgets.template("confirm")
        h, w = ref.shape
        rgb[294:330, 686:720] = 0
        rgb[294:294+h, 686:686+w] = (ref * .5).astype(np.uint8)[:, :, None]
        with patch("gil_replay.action_ui.phone_screens.selection", return_value={"phase": "selection"}):
            controls = observe_action_controls(rgb)
            self.assertEqual([(c.kind, c.state) for c in controls], [("selection_confirm", "inactive")])
        with (
            patch("gil_replay.action_ui.phone_screens.selection", return_value=None),
            patch("gil_replay.action_ui.widgets.forced_selection", return_value=None),
        ):
            self.assertFalse(any(c.kind == "selection_confirm" for c in observe_action_controls(rgb)))

    def test_synthetic_switch_prompt_requires_unique_target(self):
        rgb = frame("7-before").copy()
        # Existing Russian label and icon crops; synthetic composition.
        for name, x, y in (("switch", 598, 255), ("confirm", 686, 294)):
            ref = widgets.template(name)
            h, w = ref.shape
            rgb[y:y+h, x:x+w] = ref[:, :, None]
        with (
            patch("gil_replay.action_ui.widgets.card_panel", return_value=False),
            patch("gil_replay.action_ui.widgets.character_detail_panel", return_value=False),
            patch("gil_replay.action_ui.widgets.forced_selection", return_value=None),
            patch("gil_replay.action_ui.phone_screens.selection", return_value=None),
            patch("gil_replay.action_ui.observe_turn_hint", return_value="player"),
            patch("gil_replay.action_ui.widgets.switch_confirmation",
                  side_effect=lambda _, x: {"verified": x == 386}),
        ):
            controls = observe_action_controls(rgb)
            self.assertEqual([(c.kind, c.slot, c.state) for c in controls[1:]],
                             [("switch_confirm", 1, "active")])
            with patch("gil_replay.action_ui.widgets.switch_confirmation", return_value={"verified": True}):
                ambiguous = observe_action_controls(rgb)
                self.assertEqual([(c.kind, c.slot, c.state) for c in ambiguous[1:]],
                                 [("switch_confirm", None, "unknown")])

    def test_synthetic_end_round_prompt_has_independent_appearance(self):
        ref = widgets.template("end")
        h, w = ref.shape
        for scale, expected in ((1.0, "active"), (.5, "inactive")):
            with self.subTest(scale=scale):
                rgb = frame("7-before").copy()
                rgb[161:161+h, 94:94+w] = (ref * scale).astype(np.uint8)[:, :, None]
                controls = observe_action_controls(rgb)
                ends = [c for c in controls if c.kind == "end_round_prompt"]
                self.assertEqual([c.state for c in ends], [expected])
                self.assertEqual(ends[0].turn_hint, "player")
        self.assertFalse(any(c.kind == "end_round_prompt"
                             for c in observe_action_controls(frame("7-before"))))

    def test_transition_band_appearance_without_text(self):
        for name, expected in (("2-85", "gold"), ("2-130", "blue"), ("2-205", "muted")):
            with self.subTest(name=name):
                rgb = frame(name).copy()
                self.assertEqual(observe_transition_band(rgb), expected)
                # The text region is not used by the detector.
                rgb[168:193, 280:490] = 0
                self.assertEqual(observe_transition_band(rgb), expected)
        self.assertIsNone(observe_transition_band(frame("7-before")))
        self.assertIsNone(observe_transition_band(np.zeros((360, 772, 3), dtype=np.uint8)))

    def test_occluded_and_unbound_rows_abstain(self):
        hidden = frame("7-before").copy()
        hidden[289:330, 592:633] = 0
        controls = observe_action_controls(hidden)
        self.assertFalse(any(c.kind == "skill_button" for c in controls))
        self.assertEqual(observe_action_controls(np.zeros_like(hidden)), ())
        with patch("gil_replay.action_ui.widgets.character_detail_panel", return_value=True):
            self.assertEqual(observe_action_controls(frame("7-before")), ())

    def test_spatial_preserves_visual_state_and_turn_hint(self):
        rgb = frame("7-after")
        controls = observe_action_controls(rgb)
        geometry = frame_elements(
            rgb, phase=None, details={}, field_dice=None, presentation=None,
            roster=None, hand=None, tuning=None, banner=None,
            crop=(0, 0, 772, 360), zoom=None, source_size=(772, 360),
            controls=False, action_controls=controls,
        )
        self.assertEqual(geometry["elements"][0]["side"], "opponent")
        self.assertEqual(geometry["elements"][1]["state"], "inactive")
        self.assertEqual(geometry["elements"][1]["source_box"], [592, 289, 633, 330])
        band = frame_elements(
            frame("2-130"), phase=None, details={}, field_dice=None, presentation=None,
            roster=None, hand=None, tuning=None, banner=None,
            crop=(0, 0, 772, 360), zoom=None, source_size=(772, 360),
            controls=False, transition_band="blue",
        )
        self.assertEqual(band["elements"][0]["kind"], "transition_band")
        self.assertEqual(band["elements"][0]["identity"], "blue")
