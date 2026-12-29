"""Read calibrated English skill banners from recorded field layouts.

This identifies visible banner text and icon only. It cannot establish that
damage, resource spending or a summon actually occurred.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent / "assets" / "action_banners"
LABELS = {
    "floral_brush": "left",
    "tengu_stormcall": "left",
    "trump_card_kitty": "left",
    "vijnana_phala_mine": "right",
    "du_plama": "right",
}


@lru_cache(maxsize=None)
def _reference(label, part):
    return cv2.imread(str(ROOT / f"{label}-{part}.png"), cv2.IMREAD_GRAYSCALE)


def _score(gray, box, reference):
    if reference is None:
        return -1.0
    x, y, width, height = box
    area = gray[y-3:y+height+3, x-3:x+width+3]
    return float(cv2.matchTemplate(area, reference, cv2.TM_CCOEFF_NORMED).max())


def observe_action_banner(rgb):
    """Return a visible banner label or an explicit unknown observation.

    Accept proportional frames of the recorded layout, at least 640 px wide.
    The caller must establish the game context. Other layouts abstain.
    """
    def unknown(reason):
        return dict(label=None, verified=False, reason=reason)
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or
            rgb.ndim != 3 or rgb.shape[2] != 3):
        return unknown("invalid_frame")
    h, w = rgb.shape[:2]
    if w < 640 or abs(h / w - 360 / 772) > .015:
        return unknown("layout_unknown")
    image = cv2.resize(rgb, (772, 360), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    scores = []
    for label, side in LABELS.items():
        ix, tx = (89, 136) if side == "left" else (480, 528)
        icon = _score(gray, (ix, 86, 43, 40), _reference(label, "icon"))
        text = _score(gray, (tx, 88, 128, 34), _reference(label, "text"))
        scores.append((min(icon, text), label, icon, text))
    scores.sort(reverse=True)
    best, label, icon, text = scores[0]
    if best < .82 or best - scores[1][0] < .10:
        return unknown("banner_unverified")
    return dict(label=label, side=LABELS[label], verified=True, evidence="banner_icon_and_text",
                confidence=round(best, 3), icon_score=round(icon, 3),
                text_score=round(text, 3))


class BannerEpisodes:
    """Collapse consecutive matching frames into visible-banner observations."""

    def __init__(self, min_ms=100, max_gap_ms=750, release_ms=400):
        self.min_ms = min_ms
        self.max_gap_ms = max_gap_ms
        self.release_ms = release_ms
        self.label = None
        self.since = None
        self.last = None
        self.absent_since = None
        self.emitted = False

    def push(self, at_ms, observation):
        if self.last is not None and at_ms <= self.last:
            raise ValueError("timestamps must increase")
        gap = self.last is not None and at_ms - self.last > self.max_gap_ms
        self.last = at_ms
        label = observation.get("label") if observation.get("verified") else None
        if gap:
            self.label = self.since = self.absent_since = None
            self.emitted = False
        if label is None:
            if self.absent_since is None:
                self.absent_since = at_ms
            if not self.emitted or at_ms - self.absent_since >= self.release_ms:
                self.label = self.since = None
                self.emitted = False
            return None
        self.absent_since = None
        if label != self.label:
            self.label, self.since, self.emitted = label, at_ms, False
        if not self.emitted and at_ms - self.since >= self.min_ms:
            self.emitted = True
            return dict(label=label, side=observation.get("side"), since_ms=self.since, at_ms=at_ms,
                        evidence="repeated_banner_icon_and_text",
                        confidence=observation["confidence"])
        return None
