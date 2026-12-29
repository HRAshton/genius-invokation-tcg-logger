import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay.presence import detect_tcg_presence, normalize_viewport
from gil_replay.vision import (
    TEMPLATE_SPECS,
    PhaseTemplateDetector,
    _descriptor,
    aggregate_detections,
    detect_card_candidates,
    detect_dice,
    detect_field_dice,
    detect_language_neutral_phase,
    detect_mulligan,
    detect_reward_victory,
)


class VisionTests(unittest.TestCase):
    def test_gray_descriptor_preserves_template_similarity(self) -> None:
        for filename in ("reroll_5.jpg", "roll_result_5.jpg", "action_phase_5.jpg"):
            with Image.open(Path(__file__).parent / "fixtures" / filename) as source:
                frame = np.asarray(source.convert("RGB"))
            for crop in (frame[15:120, 100:500], frame[::2, ::2]):
                gray = Image.fromarray(crop).convert("L").resize((160, 48), Image.Resampling.BILINEAR)
                values = np.asarray(gray, dtype=np.float32) / 255.0
                dx = np.diff(values, axis=1, prepend=values[:, :1])
                dy = np.diff(values, axis=0, prepend=values[:1, :])
                legacy = np.sqrt(dx * dx + dy * dy).reshape(-1)
                legacy /= np.linalg.norm(legacy)
                self.assertGreater(float(np.dot(legacy, _descriptor(crop))), 0.9999)
        self.assertFalse(np.any(_descriptor(np.empty((0, 0, 3), dtype=np.uint8))))

    def test_roll_screens_have_language_neutral_geometry(self) -> None:
        for filename, expected in (
            ("reroll_5.jpg", "reroll"),
            ("roll_result_5.jpg", "roll_result"),
        ):
            frame = np.asarray(
                Image.open(Path(__file__).parent / "fixtures" / filename).convert("RGB")
            )
            presence = detect_tcg_presence(frame)
            normalized = normalize_viewport(frame, presence.viewport)
            label, score = detect_language_neutral_phase(normalized)
            self.assertEqual(label, expected)
            self.assertGreaterEqual(score, 0.74)

    def test_action_banner_has_language_neutral_geometry(self) -> None:
        frame = np.asarray(
            Image.open(Path(__file__).parent / "fixtures" / "action_phase_5.jpg").convert("RGB")
        )
        presence = detect_tcg_presence(frame)
        normalized = normalize_viewport(frame, presence.viewport).copy()
        label, score = detect_language_neutral_phase(normalized)
        self.assertEqual(label, "localized_phase_banner")
        self.assertGreaterEqual(score, 0.79)

    def test_field_character_edges_reject_dice_like_colors(self) -> None:
        frame = np.asarray(
            Image.open(Path(__file__).parent / "fixtures" / "reroll_5.jpg").convert("RGB")
        )
        presence = detect_tcg_presence(frame)
        normalized = normalize_viewport(frame, presence.viewport).copy()
        height, width = normalized.shape[:2]
        for x in (0.35, 0.45, 0.55):
            normalized[
                round(0.13 * height) : round(0.46 * height),
                round(x * width) : round(x * width) + 2,
            ] = 255
        self.assertEqual(detect_language_neutral_phase(normalized), (None, 0.0))

    def test_plain_field_is_not_a_language_neutral_phase(self) -> None:
        frame = np.full((444, 960, 3), (55, 115, 115), dtype=np.uint8)
        self.assertEqual(detect_language_neutral_phase(frame), (None, 0.0))

    def test_field_dice_keeps_low_saturation_electro_distinct_from_omni(self) -> None:
        hsv = np.zeros((444, 960, 3), dtype=np.uint8)
        hsv[:, :, 2] = 70
        hsv[int(0.12 * 444) : int(0.19 * 444), int(0.911 * 960) : int(0.955 * 960)] = (
            25,
            150,
            190,
        )
        samples = [(23, 70), (196, 108), (62, 140), (120, 120)]
        for index, (hue, saturation) in enumerate(samples):
            x = round(0.933 * 960)
            y = round((0.216 + 0.054 * index) * 444)
            hsv[y - 8 : y + 8, x - 8 : x + 8] = (hue, saturation, 185)
        frame = np.asarray(Image.fromarray(hsv, mode="HSV").convert("RGB"))
        result = detect_field_dice(frame)
        self.assertEqual(result["faces"], ["omni", "electro", "dendro", "anemo"])
        self.assertEqual(
            result["counts"],
            {"anemo": 1, "dendro": 1, "electro": 1, "omni": 1},
        )
        self.assertEqual(result["total"], 4)
        self.assertTrue(result["valid_layout"])

    def test_real_reroll_frame_is_detected_from_recorded_match(self) -> None:
        detector = PhaseTemplateDetector()
        frame_path = Path(__file__).parent / "fixtures" / "reroll_5.jpg"
        frame = np.asarray(Image.open(frame_path).convert("RGB"))
        presence = detect_tcg_presence(frame)
        normalized = normalize_viewport(frame, presence.viewport)
        label, score, _ = detector.detect(normalized)
        self.assertEqual(label, "reroll")
        self.assertGreater(score, 0.73)

    def test_real_roll_result_frame_uses_recorded_match_faces(self) -> None:
        frame_path = Path(__file__).parent / "fixtures" / "roll_result_004.jpg"
        frame = np.asarray(Image.open(frame_path).convert("RGB"))
        result = detect_dice(frame)
        self.assertEqual(
            result["faces"],
            ["omni", "omni", "dendro", "electro", "omni", "omni", "dendro", "cryo"],
        )

    def test_real_roll_result_frame_is_detected_from_recorded_match(self) -> None:
        detector = PhaseTemplateDetector()
        frame_path = Path(__file__).parent / "fixtures" / "roll_result_5.jpg"
        frame = np.asarray(Image.open(frame_path).convert("RGB"))
        presence = detect_tcg_presence(frame)
        normalized = normalize_viewport(frame, presence.viewport)
        label, score, _ = detector.detect(normalized)
        self.assertEqual(label, "roll_result")
        self.assertGreater(score, 0.73)

    def test_exact_phase_template_is_detected_in_normalized_region(self) -> None:
        detector = PhaseTemplateDetector()
        spec = next(item for item in TEMPLATE_SPECS if item.label == "starting_hand")
        template_path = (
            Path(__file__).parents[1]
            / "src"
            / "gil_replay"
            / "assets"
            / "templates"
            / spec.filename
        )
        template = Image.open(template_path).convert("RGB")
        frame = np.zeros((444, 960, 3), dtype=np.uint8)
        x1, y1, x2, y2 = spec.bounds
        left, top = round(x1 * 960), round(y1 * 444)
        right, bottom = round(x2 * 960), round(y2 * 444)
        resized = template.resize((right - left, bottom - top), Image.Resampling.BILINEAR)
        frame[top:bottom, left:right] = np.asarray(resized)
        label, score, _ = detector.detect(frame)
        self.assertEqual(label, "starting_hand")
        self.assertGreater(score, 0.99)

    def test_mulligan_red_markers_are_position_based(self) -> None:
        frame = np.zeros((444, 960, 3), dtype=np.uint8)
        for center in (0.36, 0.64, 0.78):
            frame[
                int(0.34 * 444) : int(0.65 * 444),
                int((center - 0.05) * 960) : int((center + 0.05) * 960),
            ] = (220, 30, 30)
        result = detect_mulligan(frame)
        self.assertEqual(result["selected_positions"], [1, 3, 4])

    def test_centered_crop_geometry_is_calibrated_from_phase_template(self) -> None:
        detector = PhaseTemplateDetector()
        spec = next(item for item in TEMPLATE_SPECS if item.label == "starting_hand")
        template_path = (
            Path(__file__).parents[1]
            / "src"
            / "gil_replay"
            / "assets"
            / "templates"
            / spec.filename
        )
        template = Image.open(template_path).convert("RGB")
        canonical = np.zeros((444, 960, 3), dtype=np.uint8)
        x1, y1, x2, y2 = spec.bounds
        left, top = round(x1 * 960), round(y1 * 444)
        right, bottom = round(x2 * 960), round(y2 * 444)
        canonical[top:bottom, left:right] = np.asarray(
            template.resize((right - left, bottom - top), Image.Resampling.BILINEAR)
        )
        cropped = canonical[22:422, 120:840]
        stretched = np.asarray(
            Image.fromarray(cropped).resize((960, 444), Image.Resampling.BILINEAR)
        )
        label, score, zoom = detector.detect_centered_crop(stretched)
        self.assertEqual(label, "starting_hand")
        self.assertGreater(score, 0.9)
        self.assertIsNotNone(zoom)

    def test_reroll_aggregation_separates_faces_from_selection(self) -> None:
        low_glow = {
            "label": "reroll",
            "at_ms": 100,
            "score": 0.91,
            "details": {
                "faces": ["pyro"] * 8,
                "face_confidences": [0.9] * 8,
                "selected_positions": [],
                "bright_fractions": [0.01] * 8,
            },
        }
        selected = {
            "label": "reroll",
            "at_ms": 200,
            "score": 0.80,
            "details": {
                "faces": ["omni"] * 8,
                "face_confidences": [0.5] * 8,
                "selected_positions": [1, 3],
                "bright_fractions": [0.2] * 8,
            },
        }
        result = aggregate_detections([low_glow, selected])
        self.assertEqual(result[0]["details"]["faces"], ["pyro"] * 8)
        self.assertEqual(result[0]["details"]["selected_positions"], [1, 3])

    def test_starting_hand_aggregation_keeps_initial_and_final_cards(self) -> None:
        initial_frame = np.zeros((8, 8, 3), dtype=np.uint8)
        final_frame = np.ones((8, 8, 3), dtype=np.uint8)
        initial_cards = [{"slot": 0, "visual_hash": "initial"}]
        final_cards = [{"slot": 0, "visual_hash": "final"}]
        detections = [
            {
                "label": "starting_hand",
                "at_ms": 100,
                "score": 0.8,
                "details": {"hand_cards": initial_cards, "selected_positions": []},
                "_initial_hand_proof_frame": initial_frame,
            },
            {
                "label": "starting_hand",
                "at_ms": 300,
                "score": 0.9,
                "details": {"hand_cards": final_cards, "selected_positions": [1]},
                "_final_hand_proof_frame": final_frame,
            },
        ]
        aggregated = aggregate_detections(detections)[0]
        self.assertEqual(aggregated["details"]["initial_hand_cards"], initial_cards)
        self.assertEqual(aggregated["details"]["final_hand_cards"], final_cards)
        self.assertEqual(aggregated["details"]["initial_hand_at_ms"], 100)
        self.assertEqual(aggregated["details"]["final_hand_at_ms"], 300)
        self.assertTrue(np.array_equal(aggregated["_initial_hand_proof_frame"], initial_frame))
        self.assertTrue(np.array_equal(aggregated["_final_hand_proof_frame"], final_frame))

    def test_reward_victory_rejects_plain_warm_screen(self) -> None:
        frame = np.full((444, 960, 3), (100, 65, 38), dtype=np.uint8)
        self.assertEqual(detect_reward_victory(frame), 0.0)

    def test_reward_victory_uses_layout_not_words(self) -> None:
        frame = np.full((444, 960, 3), (43, 24, 18), dtype=np.uint8)
        # White title-shaped glyph blocks; their actual language/content is irrelevant.
        frame[55:85, 400:560] = (230, 225, 215)
        for top in (150, 185, 220):
            frame[top : top + 26, 240:720] = (135, 94, 55)
            frame[top + 6 : top + 20, 678:700] = (58, 190, 75)
        self.assertGreaterEqual(detect_reward_victory(frame), 0.70)

    def test_real_action_phase_frame_is_detected_from_recorded_match(self) -> None:
        detector = PhaseTemplateDetector()
        frame_path = Path(__file__).parent / "fixtures" / "action_phase_5.jpg"
        frame = np.asarray(Image.open(frame_path).convert("RGB"))
        presence = detect_tcg_presence(frame)
        normalized = normalize_viewport(frame, presence.viewport)
        label, score, _ = detector.detect(normalized)
        self.assertEqual(label, "action_phase")
        self.assertGreater(score, 0.78)

    def test_real_action_phase_frame_yields_card_candidates(self) -> None:
        frame_path = Path(__file__).parent / "fixtures" / "action_phase_5.jpg"
        frame = np.asarray(Image.open(frame_path).convert("RGB"))
        presence = detect_tcg_presence(frame)
        normalized = normalize_viewport(frame, presence.viewport)
        result = detect_card_candidates(normalized)
        candidates = result["card_candidates"]
        self.assertEqual(len(candidates), 5)
        self.assertTrue(all(isinstance(score, float) for score in candidates))
        self.assertTrue(all(0.0 <= score <= 1.0 for score in candidates))
        self.assertGreater(max(candidates), 0.25)

    def test_pale_cryo_die_stays_cryo_under_bloom(self) -> None:
        frame = np.zeros((444, 960, 3), dtype=np.uint8)
        x, y = 0.644, 0.400
        x1 = int((x - 0.040) * 960)
        x2 = int((x + 0.040) * 960)
        y1 = int((y - 0.065) * 444)
        y2 = int((y + 0.065) * 444)
        frame[y1:y2, x1:x2] = np.full((y2 - y1, x2 - x1, 3), (170, 200, 220), dtype=np.uint8)
        result = detect_dice(frame)
        self.assertEqual(result["faces"][3], "cryo")


if __name__ == "__main__":
    unittest.main()
