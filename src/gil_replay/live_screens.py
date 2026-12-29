"""Screen-only preview and detail observations shared with an MCP host.

Input frames and references are RGB uint8. An MCP host owns taps, timing and
device access; this module only evaluates evidence.
"""
from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np


def _same(frame: np.ndarray, reference: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x, y, w, h = box
    left = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_RGB2GRAY)
    right = cv2.cvtColor(reference[y:y+h, x:x+w], cv2.COLOR_RGB2GRAY)
    return float(cv2.matchTemplate(left, right, cv2.TM_CCOEFF_NORMED)[0, 0])


def preview_visible(frame: np.ndarray, reference: np.ndarray) -> bool:
    if frame is None or reference is None or frame.shape != reference.shape:
        return False
    boxes = ((39, 150, 40, 60), (702, 150, 35, 60),
             (700, 7, 36, 28), (238, 157, 300, 40))
    return all(_same(frame, reference, box) > .90 for box in boxes)


def preview_four_slots(frame: np.ndarray, reference: np.ndarray) -> list[tuple[int, int]]:
    """Recognize the four-column opponent layout by its vertical card borders."""
    if not preview_visible(frame, reference) or frame.shape != (360, 772, 3):
        return []
    band = frame[65:130].min(2).mean(0)
    edge = band - (np.roll(band, 4) + np.roll(band, -4)) / 2
    borders = (238, 298, 316, 377, 395, 455, 473, 533)
    if not all(float(edge[x-2:x+3].max()) > 12 for x in borders):
        return []
    return [(268, 95), (346, 95), (425, 95), (503, 95)]


def preview_detail_visible(frame: np.ndarray, reference: np.ndarray) -> bool:
    if frame is None or reference is None or frame.shape != reference.shape:
        return False
    chrome = ((702, 150, 35, 60), (700, 7, 36, 28), (350, 156, 200, 40))
    return (all(_same(frame, reference, box) > .90 for box in chrome)
            and float(frame[60:235, 160:300].mean()) < 95
            and float(frame[55:195, 50:60].mean()) > 95)


def visible_opponent_hand_count(frame: np.ndarray) -> int | None:
    if frame is None or frame.shape != (360, 772, 3):
        return None
    slots = [frame[5:22, x-10:x+10].mean(axis=(0, 1))
             for x in (473, 505, 537, 569, 601, 633)]
    present = [bool(38 < pixel[0] < 85 and 30 < pixel[1] < 75 and
                    30 < pixel[2] < 75) for pixel in slots]
    return sum(present) if any(present) else None


def repeated_portrait_slots(portraits: list[np.ndarray]) -> set[int]:
    """Flag near-identical card interiors, not their HP badges or borders.

    Generic playable-character matching cannot establish NPC identities from
    repeated art. Explicitly calibrated NPC readers remain independent.
    """
    repeated: set[int] = set()
    for i, left in enumerate(portraits):
        if left.ndim != 3 or left.size == 0 or left.std() < 12:
            continue
        for j in range(i + 1, len(portraits)):
            right = portraits[j]
            if right.shape != left.shape or right.std() < 12:
                continue
            distance = np.abs(left.astype(np.int16) - right.astype(np.int16)).mean()
            if distance <= 14 and cv2.matchTemplate(left, right, cv2.TM_CCOEFF_NORMED)[0, 0] >= .93:
                repeated.update((i, j))
    return repeated


def match_enlarged_character(frame: np.ndarray,
                             faces: Mapping[int, np.ndarray]) -> dict:
    if frame is None or frame.shape != (360, 772, 3) or not faces:
        return {"id": None, "confidence": "unknown"}
    sample = frame[59:192, 62:135].astype(np.float32)
    scores = []
    for card_id, face in faces.items():
        reference = cv2.resize(face, (93, 162), interpolation=cv2.INTER_AREA)[20:153, 10:83]
        scores.append((float(np.abs(sample - reference.astype(np.float32)).mean()), card_id))
    if len(scores) < 2:
        return {"id": None, "confidence": "unknown"}
    scores.sort()
    distance, card_id = scores[0]
    margin = scores[1][0] - distance
    if distance > 42 or margin < 10:
        return {"id": None, "confidence": "unknown"}
    return {"id": card_id, "distance": round(distance, 1), "margin": round(margin, 1)}

def hand_detail_visible(frame, reference):
    """Calibrated event tooltip over a five-card hand, including blank exit area."""
    if frame is None or reference is None or frame.shape != (360,772,3) or frame.shape != reference.shape:
        return False
    return all(_same(frame,reference,box) > .94 for box in
               ((52,42,95,159),(155,40,149,252),(480,248,74,105),(503,156,38,39)))
