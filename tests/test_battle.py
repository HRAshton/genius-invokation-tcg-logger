import unittest

import numpy as np

from gil_replay.battle import (
    BATTLE_IMAGE_NUMBER_BOUNDS,
    BattleCounterDetector,
    parse_battle_counter,
)


def visual_counter_frame(index: int) -> np.ndarray:
    frame = np.zeros((444, 960, 3), dtype=np.uint8)
    x1, y1, x2, y2 = BATTLE_IMAGE_NUMBER_BOUNDS
    left, top = round(x1 * frame.shape[1]), round(y1 * frame.shape[0])

    # Draw the fixed-position numeric suffix only. The localized word to its
    # left is intentionally absent from this synthetic fixture.
    if index == 1:
        frame[top + 3 : top + 13, left + 4 : left + 7] = 255
    else:
        frame[top + 3 : top + 5, left + 1 : left + 7] = 255
        frame[top + 7 : top + 9, left + 1 : left + 7] = 255
        frame[top + 11 : top + 13, left + 1 : left + 7] = 255
        frame[top + 4 : top + 8, left + 5 : left + 7] = 255
        frame[top + 8 : top + 12, left + 1 : left + 3] = 255

    # Shared slash and trailing 2.
    frame[top + 3 : top + 13, left + 9 : left + 11] = 255
    frame[top + 3 : top + 5, left + 14 : left + 20] = 255
    frame[top + 7 : top + 9, left + 14 : left + 20] = 255
    frame[top + 11 : top + 13, left + 14 : left + 20] = 255
    frame[top + 4 : top + 8, left + 18 : left + 20] = 255
    frame[top + 8 : top + 12, left + 14 : left + 16] = 255
    return frame


class BattleCounterTests(unittest.TestCase):
    def test_numeric_counter_is_locale_independent(self) -> None:
        self.assertEqual(parse_battle_counter("1/2"), (1, 2))
        self.assertEqual(parse_battle_counter("Battle 2/2"), (2, 2))
        self.assertEqual(parse_battle_counter("戦闘 1 / 2"), (1, 2))

    def test_spurious_prefix_digit_is_ignored(self) -> None:
        self.assertEqual(parse_battle_counter("31/2"), (1, 2))

    def test_invalid_counter_is_rejected(self) -> None:
        self.assertIsNone(parse_battle_counter("3/2"))
        self.assertIsNone(parse_battle_counter("1/3"))
        self.assertIsNone(parse_battle_counter("no counter"))

    def test_image_fallback_recognizes_both_supported_multibattle_states(self) -> None:
        detector = BattleCounterDetector()
        detector.executable = None

        first = detector.detect(visual_counter_frame(1))
        second = detector.detect(visual_counter_frame(2))

        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertEqual((first.index, first.total, first.method), (1, 2, "image_geometry"))
        self.assertEqual((second.index, second.total, second.method), (2, 2, "image_geometry"))

    def test_image_fallback_rejects_a_frame_without_the_numeric_suffix(self) -> None:
        detector = BattleCounterDetector()
        detector.executable = None

        self.assertIsNone(detector.detect(np.zeros((444, 960, 3), dtype=np.uint8)))


if __name__ == "__main__":
    unittest.main()
