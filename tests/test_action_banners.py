import unittest
from pathlib import Path

import cv2
import numpy as np

from gil_replay.action_banners import BannerEpisodes, observe_action_banner

FIXTURES = Path(__file__).parent / "fixtures" / "video_actions"


def frame(name, width=772):
    bgr = cv2.imread(str(FIXTURES / f"{name}.png"))
    if bgr is None:
        raise RuntimeError(f"Missing fixture {name}")
    bgr = cv2.resize(bgr, (width, round(360 * width / 772)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class ActionBannerTests(unittest.TestCase):
    def test_labeled_banners_at_multiple_sizes(self):
        cases = {
            "2-banner-test": "floral_brush",
            "3-banner-test": "floral_brush",
            "4-banner-ref": "floral_brush",
            "7-banner-ref": "tengu_stormcall",
            "7-banner-test": "tengu_stormcall",
            "4-kitty": "trump_card_kitty",
            "4-du-plama": "du_plama",
            "7-mine-next": "vijnana_phala_mine",
            "7-mine-holdout": "vijnana_phala_mine",
        }
        for name, label in cases.items():
            for width in (1920, 1280, 854, 772, 640):
                with self.subTest(name=name, width=width):
                    result = observe_action_banner(frame(name, width))
                    self.assertTrue(result["verified"], result)
                    self.assertEqual(result["label"], label)

    def test_no_identity_from_tooltip_or_transition(self):
        for name in ("4-before", "4-tooltip", "4-banner-test", "4-after",
                     "4-du-holdout", "4-kitty-holdout", "7-tooltip", "7-mine",
                     "7-after", "3-tooltip", "3-after", "2-after"):
            with self.subTest(name=name):
                self.assertIsNone(observe_action_banner(frame(name))["label"])

    def test_requires_both_text_and_icon(self):
        image = frame("4-banner-ref")
        for box in ((136, 88, 264, 122), (89, 86, 132, 126)):
            x, y, right, bottom = box
            damaged = image.copy()
            damaged[y:bottom, x:right] = 0
            self.assertFalse(observe_action_banner(damaged)["verified"])

    def test_invalid_layout_abstains(self):
        for image in (None, np.zeros((360, 772), np.uint8),
                      np.zeros((360, 772, 3), np.float32), frame("4-banner-ref", 386),
                      np.zeros((720, 1280, 3), np.uint8)):
            self.assertFalse(observe_action_banner(image)["verified"])

    def test_episode_requires_repetition_and_deduplicates(self):
        tracker = BannerEpisodes()
        banner = observe_action_banner(frame("7-banner-test"))
        self.assertIsNone(tracker.push(0, banner))
        self.assertIsNone(tracker.push(50, {}))
        self.assertIsNone(tracker.push(100, banner))
        self.assertEqual(tracker.push(250, banner)["label"], "tengu_stormcall")
        self.assertIsNone(tracker.push(400, banner))
        self.assertIsNone(tracker.push(500, {}))
        self.assertIsNone(tracker.push(600, banner))
        self.assertIsNone(tracker.push(700, {}))
        self.assertIsNone(tracker.push(1100, {}))
        self.assertIsNone(tracker.push(1200, banner))
        self.assertIsNotNone(tracker.push(1350, banner))

    def test_gap_and_nonmonotonic_time(self):
        tracker = BannerEpisodes()
        banner = observe_action_banner(frame("4-kitty"))
        self.assertIsNone(tracker.push(0, banner))
        self.assertIsNone(tracker.push(1000, banner))
        with self.assertRaises(ValueError):
            tracker.push(1000, banner)

    def test_stream_analyzer_exposes_banner(self):
        from gil_replay.stream import StreamFrameAnalyzer

        analysis = StreamFrameAnalyzer().analyze(0, frame("4-banner-ref"))
        self.assertEqual(analysis.action_banner["label"], "floral_brush")


if __name__ == "__main__":
    unittest.main()
