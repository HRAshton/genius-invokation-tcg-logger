import unittest
from unittest.mock import patch

import numpy as np

from gil_replay.recognition import (
    CARD_PRESENTATION_REGION,
    CARD_PRESENTATION_REGIONS,
    PLAYER_PRESENTATION_CONTEXT_REGION,
    TALL_CHARACTER_SLOT_REGIONS,
    TALL_OPPONENT_PRESENTATION_REGION,
    detect_action_hand_count,
    detect_card_presentation,
    detect_elemental_tuning,
    detect_starting_hand_layout,
    observe_action_hand,
    observe_character_roster,
    observe_starting_hand,
)
from gil_replay.stream import (
    CardPresentationSegmenter,
    ElementalTuningSegmenter,
    FrameAnalysis,
)
from gil_replay.visual_identity import VisualCandidate


def _analysis(at_ms: int, presentation: dict | None) -> FrameAnalysis:
    return FrameAnalysis(
        at_ms=at_ms,
        presence={"score": 1.0},
        phase=None,
        phase_score=0.0,
        details={},
        card_presentation=presentation,
    )


class RecognitionTests(unittest.TestCase):
    def test_tall_roster_selects_the_best_bounded_card_position(self) -> None:
        frame = np.indices((444, 960)).sum(axis=0) % 2
        frame = np.repeat((frame * 180 + 40)[:, :, None], 3, axis=2).astype(np.uint8)

        def ranking(matcher, image, *, actor_side):
            upper_height = round(0.42 * 444) - round(0.15 * 444)
            is_upper_position = image.shape[0] == upper_height
            return [
                {
                    "entity_id": "1303" if is_upper_position else "wrong",
                    "entity_kind": "character",
                    "name_en": "Bennett" if is_upper_position else "Wrong",
                    "distance": 6 if is_upper_position else 19,
                    "confidence": 0.90 if is_upper_position else 0.70,
                    "view_votes": 4,
                    "consensus_score": 0.40 if is_upper_position else 0.02,
                }
            ]

        with patch("gil_replay.recognition._rank_character_candidates", side_effect=ranking):
            observations = observe_character_roster(frame, tall_layout=True)
        slot = next(
            item for item in observations if item["actor_side"] == "opponent" and item["slot"] == 1
        )
        self.assertEqual(slot["region"], TALL_CHARACTER_SLOT_REGIONS["opponent"][1][0])
        self.assertEqual(slot["candidates"][0]["name_en"], "Bennett")

    def test_tall_opponent_presentation_prefers_its_resolved_crop(self) -> None:
        frame = np.full((444, 960, 3), 90, dtype=np.uint8)
        x1, y1, x2, y2 = TALL_OPPONENT_PRESENTATION_REGION
        left, top = round(x1 * 960), round(y1 * 444)
        right, bottom = round(x2 * 960), round(y2 * 444)
        rng = np.random.default_rng(11)
        frame[top:bottom, left:right] = rng.integers(
            0,
            256,
            size=(bottom - top, right - left, 3),
            dtype=np.uint8,
        )

        def rank_presentation(matcher, image):
            if image.shape[:2] == (bottom - top, right - left):
                match = {
                    "entity_id": "332004",
                    "entity_kind": "card",
                    "name_en": "Strategize",
                    "confidence": 0.9,
                }
                return [match], match
            return [], None

        with patch(
            "gil_replay.recognition._rank_presentation_candidates",
            side_effect=rank_presentation,
        ):
            result = detect_card_presentation(frame, tall_layout=True)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["region"], TALL_OPPONENT_PRESENTATION_REGION)
        self.assertEqual(result["match"]["name_en"], "Strategize")

    def test_tall_presentation_skips_catalog_for_middle_band_texture(self) -> None:
        frame = np.full((444, 960, 3), 90, dtype=np.uint8)
        x1, y1, x2, y2 = TALL_OPPONENT_PRESENTATION_REGION
        left, top = round(x1 * 960), round(y1 * 444)
        right, bottom = round(x2 * 960), round(y2 * 444)
        third = (bottom - top) // 3
        rng = np.random.default_rng(12)
        frame[top + third : top + 2 * third, left:right] = rng.integers(
            0,
            256,
            size=(third, right - left, 3),
            dtype=np.uint8,
        )
        ranked_shapes = []

        def rank_presentation(matcher, image):
            ranked_shapes.append(image.shape[:2])
            return [], None

        with patch(
            "gil_replay.recognition._rank_presentation_candidates",
            side_effect=rank_presentation,
        ):
            detect_card_presentation(frame, tall_layout=True)
        self.assertNotIn((bottom - top, right - left), ranked_shapes)

    def test_character_roster_omits_flat_opponent_background_slots(self) -> None:
        frame = np.full((100, 200, 3), 160, dtype=np.uint8)
        for x in range(91, 109):
            frame[11:44, x] = 255 if x % 2 else 0
        observed = observe_character_roster(frame)
        opponent_slots = [item["slot"] for item in observed if item["actor_side"] == "opponent"]
        player_slots = [item["slot"] for item in observed if item["actor_side"] == "player"]
        self.assertEqual(opponent_slots, [1])
        self.assertEqual(player_slots, [0, 1, 2])

    def test_elemental_tuning_requires_the_bright_right_card_geometry(self) -> None:
        blank = np.full((444, 960, 3), 80, dtype=np.uint8)
        self.assertIsNone(detect_elemental_tuning(blank))
        frame = blank.copy()
        rng = np.random.default_rng(7)
        frame[round(0.57 * 444) : round(0.63 * 444), round(0.25 * 960) : round(0.82 * 960)] = 170
        frame[round(0.49 * 444) : round(0.55 * 444), round(0.25 * 960) : round(0.82 * 960)] = 90
        frame[round(0.28 * 444) : round(0.73 * 444), round(0.858 * 960) : round(0.972 * 960)] = (
            rng.integers(0, 256, size=(round(0.45 * 444), round(0.114 * 960), 3), dtype=np.uint8)
        )
        result = detect_elemental_tuning(frame)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["actor_side"], "player")

    def test_tuning_segmenter_deduplicates_consecutive_frames(self) -> None:
        segmenter = ElementalTuningSegmenter()
        tuning = {
            "actor_side": "player",
            "region": [0.8, 0.2, 0.9, 0.7],
            "score": 0.9,
            "visual_hash": "0123456789abcdef",
            "candidates": [],
        }
        first = FrameAnalysis(1000, {"score": 1.0}, None, 0.0, {}, elemental_tuning=tuning)
        second = FrameAnalysis(1250, {"score": 1.0}, None, 0.0, {}, elemental_tuning=tuning)
        clear = FrameAnalysis(3000, {"score": 1.0}, None, 0.0, {})
        self.assertEqual(segmenter.push(first), [])
        self.assertEqual(segmenter.push(second), [])
        completed = segmenter.push(clear)
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]["samples"], 2)

    def test_action_hand_count_uses_regular_strong_fan_edges(self) -> None:
        frame = np.full((444, 960, 3), 80, dtype=np.uint8)
        y1, y2 = round(0.72 * 444), round(0.98 * 444)
        for position in (0.39, 0.48, 0.57, 0.66, 0.75):
            x = round(position * 960)
            frame[y1:y2, x : x + 3] = 245
        result = detect_action_hand_count(frame)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["count"], 4)

    def test_post_mulligan_layout_requires_all_ten_full_card_borders(self) -> None:
        frame = np.full((444, 960, 3), 80, dtype=np.uint8)
        y1, y2 = round(0.30 * 444), round(0.68 * 444)
        for center in (0.22, 0.36, 0.50, 0.64, 0.78):
            for edge in (center - 0.055, center + 0.055):
                x = round(edge * 960)
                frame[y1:y2, x : x + 3] = 245
        self.assertIsNotNone(detect_starting_hand_layout(frame))
        missing_edge = round(0.835 * 960)
        frame[y1:y2, missing_edge - 15 : missing_edge + 15] = 80
        self.assertIsNone(detect_starting_hand_layout(frame))

    def test_action_hand_count_ignores_weak_animation_edges(self) -> None:
        frame = np.full((444, 960, 3), 80, dtype=np.uint8)
        y1, y2 = round(0.72 * 444), round(0.98 * 444)
        for position in (0.39, 0.48, 0.57, 0.66, 0.75):
            x = round(position * 960)
            frame[y1:y2, x : x + 3] = 95
        self.assertIsNone(detect_action_hand_count(frame))

    def test_action_hand_count_rejects_character_edges_that_stop_above_bottom(self) -> None:
        frame = np.full((444, 960, 3), 80, dtype=np.uint8)
        y1, y2 = round(0.72 * 444), round(0.88 * 444)
        for position in (0.39, 0.48, 0.57, 0.66, 0.75):
            x = round(position * 960)
            frame[y1:y2, x : x + 3] = 245
        self.assertIsNone(detect_action_hand_count(frame))

    def test_action_hand_ranks_upper_profile_without_asserting_partial_matches(self) -> None:
        class Matcher:
            profiles: list[str] = []

            def rank(self, image, *, entity_kind, visual_profile="full", limit=3):
                self.profiles.append(visual_profile)
                return []

            def match(self, image, *, entity_kind, visual_profile="full"):
                raise AssertionError("partial action-hand crops must not assert direct matches")

        observed = observe_action_hand(
            np.full((444, 960, 3), 80, dtype=np.uint8),
            Matcher(),  # type: ignore[arg-type]
        )
        self.assertEqual([item["slot"] for item in observed], [0, 1, 2, 3, 4])
        self.assertEqual(Matcher.profiles, ["upper"] * 10)

    def test_action_hand_combines_complete_and_inset_views(self) -> None:
        class Catalog:
            revision = "revision"
            cards: dict = {}

        class Matcher:
            catalog = Catalog()

            def rank(self, image, *, entity_kind, visual_profile="full", limit=3):
                if image.shape[0] > 120:
                    return [
                        VisualCandidate("wrong", "card", "Wrong", 12, 0.82),
                        VisualCandidate("right", "card", "Right", 13, 0.81),
                    ]
                return [
                    VisualCandidate("right", "card", "Right", 8, 0.88),
                    VisualCandidate("wrong", "card", "Wrong", 14, 0.79),
                ]

        observed = observe_action_hand(
            np.full((444, 960, 3), 80, dtype=np.uint8),
            Matcher(),  # type: ignore[arg-type]
            hand_count=1,
        )
        self.assertEqual(observed[0]["candidates"][0]["entity_id"], "right")
        self.assertEqual(observed[0]["candidates"][0]["view_votes"], 2)
        self.assertEqual(observed[0]["candidates"][0]["inset_confidence"], 0.88)

    def test_action_hand_uses_current_visible_card_count(self) -> None:
        observed = observe_action_hand(
            np.full((444, 960, 3), 80, dtype=np.uint8),
            hand_count=3,
        )
        self.assertEqual([item["slot"] for item in observed], [0, 1, 2])

    def test_large_action_hands_compress_to_the_supported_fan_width(self) -> None:
        observed = observe_action_hand(
            np.full((444, 960, 3), 80, dtype=np.uint8),
            hand_count=7,
        )
        centers = [round((item["region"][0] + item["region"][2]) / 2, 3) for item in observed]
        self.assertEqual(centers, [0.33, 0.41, 0.49, 0.57, 0.65, 0.73, 0.81])

    def test_starting_hand_keeps_order_and_uses_card_matcher(self) -> None:
        class Matcher:
            def rank(self, image, *, entity_kind, visual_profile="full", limit=3):
                self.ranked_shapes.append(image.shape)
                self.kinds.append(entity_kind)
                return []

            def match(self, image, *, entity_kind):
                return None

            ranked_shapes: list[tuple[int, ...]] = []
            kinds: list[str] = []

        matcher = Matcher()
        frame = np.full((444, 960, 3), 80, dtype=np.uint8)
        observed = observe_starting_hand(frame, matcher)  # type: ignore[arg-type]
        self.assertEqual([item["slot"] for item in observed], [0, 1, 2, 3, 4])
        self.assertTrue(all(item["candidates"] == [] for item in observed))
        self.assertEqual(matcher.kinds, ["card"] * 5)
        self.assertTrue(
            all(
                180 <= shape[0] <= 183 and 104 <= shape[1] <= 107 for shape in matcher.ranked_shapes
            )
        )

    def test_player_card_region_covers_left_side_presentation(self) -> None:
        frame = np.full((444, 960, 3), 90, dtype=np.uint8)
        for region in (
            CARD_PRESENTATION_REGIONS["player"],
            PLAYER_PRESENTATION_CONTEXT_REGION,
        ):
            x1, y1, x2, y2 = region
            left, top = round(x1 * 960), round(y1 * 444)
            right, bottom = round(x2 * 960), round(y2 * 444)
            for y in range(top, bottom):
                for x in range(left, right):
                    frame[y, x] = (245, 245, 245) if (x // 4 + y // 4) % 2 else (145, 145, 145)
        result = detect_card_presentation(frame)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["actor_side"], "player")

    def test_large_card_artwork_is_detected_without_text(self) -> None:
        frame = np.full((444, 960, 3), 90, dtype=np.uint8)
        x1, y1, x2, y2 = CARD_PRESENTATION_REGION
        left, top = round(x1 * 960), round(y1 * 444)
        right, bottom = round(x2 * 960), round(y2 * 444)
        for y in range(top, bottom):
            for x in range(left, right):
                if (x // 5 + y // 5) % 2:
                    frame[y, x] = (250, 250, 250)
                else:
                    frame[y, x] = (10, 10, 10)
        result = detect_card_presentation(frame)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["stage"], "artwork")
        self.assertEqual(len(result["visual_hash"]), 16)

    def test_plain_field_does_not_create_card_action(self) -> None:
        frame = np.full((444, 960, 3), (55, 115, 115), dtype=np.uint8)
        self.assertIsNone(detect_card_presentation(frame))

    def test_animation_is_deduplicated_and_flash_only_is_discarded(self) -> None:
        segmenter = CardPresentationSegmenter(max_gap_ms=500)
        flash = {"stage": "flash", "score": 0.9, "region": CARD_PRESENTATION_REGION}
        artwork = {
            "stage": "artwork",
            "score": 0.95,
            "region": CARD_PRESENTATION_REGION,
            "visual_hash": "0123456789abcdef",
        }
        self.assertEqual(segmenter.push(_analysis(0, flash)), [])
        self.assertEqual(segmenter.push(_analysis(250, artwork)), [])
        result = segmenter.push(_analysis(1000, None))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["samples"], 2)
        self.assertEqual(result[0]["visual_hash"], "0123456789abcdef")

        flash_only = CardPresentationSegmenter(max_gap_ms=500)
        flash_only.push(_analysis(0, flash))
        self.assertEqual(flash_only.flush(), [])


if __name__ == "__main__":
    unittest.main()
