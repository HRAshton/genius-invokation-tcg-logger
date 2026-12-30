"""Optional, explicitly calibrated complete aura-strip observation.

No built-in layout claims complete coverage. A caller must supply all possible
positions and positive empty-patch references from a reviewed layout. An
unreadable position invalidates the entire set, including an empty set.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .character_tracking import AURA_ELEMENTS, CharacterFact, Side
from .video_auras import read_aura


@dataclass(frozen=True)
class AuraPosition:
    """Center and reviewed 21×21 RGB empty references for one icon position."""

    x: int
    y: int
    empty_references: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class AuraStripCalibration:
    """Caller asserts the listed positions cover the entire visible strip."""

    positions: tuple[AuraPosition, ...]
    expected_positions: int
    complete: bool = False


def _matches_empty(patch: np.ndarray, reference: np.ndarray) -> bool:
    if (not isinstance(reference, np.ndarray) or reference.shape != (21, 21, 3)
            or reference.dtype != np.uint8 or not np.ptp(reference, axis=(0, 1)).any()):
        return False
    # Correlation alone can match a differently colored patch.
    score = float(cv2.matchTemplate(patch, reference, cv2.TM_CCOEFF_NORMED)[0, 0])
    difference = float(np.abs(patch.astype(np.int16) - reference.astype(np.int16)).mean())
    return score >= .97 and difference <= 10


def observe_aura_strip(
    frame: np.ndarray, side: Side, slot: int, calibration: AuraStripCalibration,
) -> CharacterFact | None:
    """Return a complete set only if every position is positively classified.

    The caller must separately confirm the character slot and field layout.
    The returned fact still requires temporal confirmation before Replay use.
    """
    if (not isinstance(frame, np.ndarray) or frame.shape != (360, 772, 3)
            or frame.dtype != np.uint8 or side not in ("player", "opponent")
            or type(slot) is not int or not 0 <= slot < 3
            or not calibration.complete or type(calibration.expected_positions) is not int
            or calibration.expected_positions < 1
            or len(calibration.positions) != calibration.expected_positions):
        return None
    elements: set[str] = set()
    centers: list[tuple[int, int]] = []
    for position in calibration.positions:
        x, y = position.x, position.y
        if (type(x) is not int or type(y) is not int or not 11 <= x < 761
                or not 11 <= y < 349 or not position.empty_references
                or any(abs(x - px) <= 20 and abs(y - py) <= 20 for px, py in centers)):
            return None
        centers.append((x, y))
        # Invalid references invalidate calibration even if an icon matches.
        if any(not isinstance(ref, np.ndarray) or ref.shape != (21, 21, 3)
               or ref.dtype != np.uint8 or not np.ptp(ref, axis=(0, 1)).any()
               for ref in position.empty_references):
            return None
        patch = frame[y-10:y+11, x-10:x+11]
        empty = any(_matches_empty(patch, ref) for ref in position.empty_references)
        element = read_aura(frame, x, y).get("element")
        positive = isinstance(element, str) and element in AURA_ELEMENTS
        if empty == positive:
            return None  # Neither verified, or conflicting evidence.
        if positive and isinstance(element, str):
            if element in elements:
                return None  # Duplicate icon or ambiguous placement.
            elements.add(element)
    return CharacterFact(side, slot, "aura_set", tuple(sorted(elements)))
