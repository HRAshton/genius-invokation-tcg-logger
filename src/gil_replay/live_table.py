"""Reusable observations from a live phone field frame.

This module receives RGB frames and never sends game input. Geometry is passed
in normalized coordinates where possible, so callers can calibrate a new UI
without changing the observation schema.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

PHONE_DICE_Y = (85, 104, 122, 141, 160, 179, 198, 217, 236, 255)


def _face(hue: float, saturation: float, value: float) -> str | None:
    # PIL hue 0..255; thresholds were calibrated on phone action-field icons.
    h = hue * 180.0 / 255.0
    if value < 145:
        return None
    if 10 <= h <= 30 and 30 <= saturation <= 85:
        return "omni"
    if 130 <= h <= 150 and 75 <= saturation <= 145:
        return "electro"
    if 100 <= h <= 120 and saturation >= 100:
        return "hydro"
    if 35 <= h <= 55 and saturation >= 120:
        return "dendro"
    if 78 <= h <= 95 and saturation >= 120:
        return "cryo"
    if 0 <= h <= 18 and saturation >= 125:
        return "pyro"
    if 18 <= h <= 35 and saturation >= 125:
        return "geo"
    if 60 <= h <= 80 and saturation >= 100:
        return "anemo"
    return None


def observe_phone_dice(frame: np.ndarray) -> dict[str, Any]:
    """Return visible dice and abstain when a populated slot has unclear color."""
    if frame.shape != (360, 772, 3) or frame.dtype != np.uint8:
        return {"faces": [], "total": None, "verified": False, "reason": "layout_unknown"}
    # Only the dice column is used. Converting the full board on every
    # video frame wastes work and can dominate a live logger's CPU budget.
    hsv = np.asarray(Image.fromarray(frame[:, 715:725], "RGB").convert("HSV"))
    slots = []
    for y in PHONE_DICE_Y:
        hue, sat, val = np.median(hsv[y - 5:y + 5], axis=(0, 1))
        face = _face(float(hue), float(sat), float(val))
        # Pale Cryo and saturated Anemo overlap in hue on the phone.
        color = frame[y-4:y+2,716:724].mean((0,1))
        if np.linalg.norm(color - (129,182,180)) <= 21:
            face = "cryo"
        elif (np.linalg.norm(color - (76,182,160)) <= 21 or
              (np.linalg.norm(color - (76,182,160)) <= 30 and np.std(color - (76,182,160)) <= 7)):
            face = "anemo"
        # A bright unclassified icon is occupied but unreadable. Treating it
        # as empty can silently shorten a contiguous dice pool.
        slots.append("?" if face is None and val >= 145 else face)
    present = [face for face in slots if face is not None]
    contiguous = slots == present + [None] * (len(slots) - len(present))
    verified = contiguous and bool(present) and "?" not in present
    return {"faces": present if verified else [], "total": len(present) if verified else None,
            "verified": verified, "slots": slots,
            "counts": dict(Counter(present)) if verified else {}}


def observe_phone_dice_sequence(frames: Sequence[np.ndarray]) -> dict[str, Any]:
    """Require agreement across frames before reporting a dice pool.

    Slot order matters for rerolls. Disagreement stays unknown even when
    two different readings have the same elemental counts.
    """
    readings = [observe_phone_dice(frame) for frame in frames]
    if len(readings) < 2:
        return dict(faces=[], total=None, verified=False, reason="insufficient_frames")
    slots = [values[0] if all(v == values[0] for v in values) else "?"
             for values in zip(*(r.get("slots", []) for r in readings), strict=False)]
    if (all(r.get("verified") for r in readings) and slots and "?" not in slots):
        return dict(readings[-1], slots=slots)
    return dict(faces=[], total=None, verified=False, slots=slots, counts={},
                reason="unstable_or_unverified")


def observe_active_slot(frame: np.ndarray, centers: Sequence[int], *, top_y: int = 197) -> dict[str, Any]:
    """Detect the raised active portrait among any supplied card centers."""
    if frame.ndim != 3 or frame.shape[2] != 3 or len(centers) < 2:
        return {"slot": None, "verified": False}
    height, width = frame.shape[:2]
    if not 5 <= top_y < height - 5 or any(x < 34 or x >= width - 6 for x in centers):
        return {"slot": None, "verified": False}
    def read(y):
        levels = [float(frame[y - 2:y + 3, x - 29:x - 23, 2].mean()) for x in centers]
        order = np.argsort(levels)
        return int(order[0]), levels[int(order[1])] - levels[int(order[0])]
    slot, margin = read(top_y)
    if margin <= 35 and top_y == 197:
        # The raised card's border can shimmer across the original scan row.
        # Require the same independently separated slot on all adjacent rows.
        nearby = [read(y) for y in (199, 200, 201)]
        if all(i == nearby[0][0] and m > 35 for i,m in nearby):
            slot, margin = nearby[0][0], min(m for _,m in nearby)
    return {"slot": slot if margin > 35 else None,
            "verified": bool(margin > 35), "margin": round(float(margin), 1)}


def observe_live_table(frame: np.ndarray, roster: Sequence[int | None],
                       centers: Sequence[int]) -> dict[str, Any]:
    """Compact facts for MCP, logger and planner; uncertain fields remain null."""
    active = observe_active_slot(frame, centers)
    dice = observe_phone_dice(frame)
    slot = active["slot"]
    from .phone_objects import attach, observe_objects
    table = {"schema": "gil.live_table.v1", "active_slot": slot,
            "active_character_id": roster[slot] if slot is not None and slot < len(roster) else None,
            "dice": dice, "characters": list(roster),
            "field_objects": {"ours": None, "opponent": None},
            "unresolved": ["field_objects", "hp", "energy", "auras", "passives"]}
    return attach(table, observe_objects(frame))
