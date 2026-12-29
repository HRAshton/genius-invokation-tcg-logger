"""Identify visible elemental icons at supplied video HUD coordinates."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@lru_cache(maxsize=1)
def _icons():
    with np.load(Path(__file__).parent / "assets" / "video_auras.npz",
                 allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def read_aura(rgb, x, y):
    """Read an icon candidate. An unrecognized icon remains unknown."""
    if (not isinstance(rgb, np.ndarray) or rgb.shape != (360, 772, 3)
            or rgb.dtype != np.uint8 or not isinstance(x, int) or not isinstance(y, int)
            or not (11 <= x < 761 and 11 <= y < 349)):
        return dict(element=None, reason="layout_unknown")
    patch = rgb[y-10:y+11, x-10:x+11]
    scores = sorted(((float(cv2.matchTemplate(patch, icon, cv2.TM_CCOEFF_NORMED).max()), label)
                     for label, icon in _icons().items()), reverse=True)
    best, label = scores[0]
    margin = best - scores[1][0]
    if best < .75 or margin < .12:
        return dict(element=None, reason="icon_unverified")
    return dict(element=label, confidence=round(best, 3), margin=round(margin, 3),
                reason="icon_match")
