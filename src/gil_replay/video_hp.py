"""Read calibrated HP glyphs in saved-video layouts at supplied HUD centers.

The caller must establish the slot geometry and a visible HP badge. This
reader does not infer characters, active slots, defeated status or effects.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@lru_cache(maxsize=1)
def _references():
    with np.load(Path(__file__).parent / "assets" / "video_hp.npz", allow_pickle=False) as data:
        return data["tiles"], data["labels"]


def read_hp(rgb, x, y):
    def unknown(reason):
        return dict(hp=None, verified=False, reason=reason)

    if (not isinstance(rgb, np.ndarray) or rgb.shape != (360, 772, 3)
            or rgb.dtype != np.uint8):
        return unknown("layout_unknown")
    if not isinstance(x, int) or not isinstance(y, int) or not (10 <= x < 762 and 10 <= y < 350):
        return unknown("center_out_of_bounds")
    gray = cv2.cvtColor(rgb[y-10:y+11, x-10:x+11], cv2.COLOR_RGB2GRAY)
    tiles, labels = _references()
    scores: dict[int, float] = {}
    for tile, label in zip(tiles, labels, strict=False):
        score = float(cv2.matchTemplate(gray, tile, cv2.TM_CCOEFF_NORMED).max())
        label = int(label)
        scores[label] = max(scores.get(label, -1), score)
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    hp, best = ranked[0]
    margin = best - ranked[1][1]
    if best < .68 or margin < .08:
        return unknown("glyph_ambiguous")
    return dict(hp=hp, verified=True, confidence=round(best, 3), margin=round(margin, 3))
