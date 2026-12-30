"""Load bounded, local combat-indicator calibration profiles."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, cast

import numpy as np

from .character_item_profile import (
    MAX_PROFILE_BYTES,
    ItemProfileError,
    LocalImageReferences,
    _fields,
    _invalid_constant,
    _object,
    _read_limited,
    parse_box,
)
from .character_tracking import Side
from .combat_cues import Box, CombatCueSpec, CueAnchor, CueBinding, CueKind, boxes_overlap

_NAME = re.compile(r"[a-z][a-z0-9_]{0,47}\Z")
_KINDS = ("damage_number", "healing_number", "reaction", "skill")


class CombatCueProfileError(ValueError):
    """Invalid or unreadable local combat cue calibration."""


def _anchor(row: Any, images: LocalImageReferences) -> CueAnchor:
    row = _fields(row, {"box", "image"}, "combat anchor")
    box = parse_box(row.get("box"))
    image = images.load(row.get("image"), box)
    if box[2] < 2 or box[3] < 2 or not np.ptp(image, axis=(0, 1)).any():
        raise CombatCueProfileError("Combat references require visual texture")
    return CueAnchor(box, image)


def _binding(
    row: Any, images: LocalImageReferences, occupied: list[Box],
) -> CueBinding | None:
    if row is None:
        return None
    row = _fields(row, {"side", "slot", "anchors"}, "combat binding")
    side, slot, anchors = (row.get(k) for k in ("side", "slot", "anchors"))
    if (side not in ("player", "opponent") or type(slot) is not int or not 0 <= slot < 3
            or not isinstance(anchors, list) or not 2 <= len(anchors) <= 4):
        raise CombatCueProfileError("Binding requires a side, slot and 2 to 4 anchors")
    loaded = []
    for raw in anchors:
        anchor = _anchor(raw, images)
        if any(boxes_overlap(anchor.box, box) for box in occupied):
            raise CombatCueProfileError("Binding anchors must be independent and nonoverlapping")
        occupied.append(anchor.box)
        loaded.append(anchor)
    return CueBinding((cast(Side, side), slot), tuple(loaded))


def load_combat_cue_profile(path: Path | str) -> tuple[CombatCueSpec, ...]:
    """Read schema gil.combat-calibration.v1 using bounded local image paths.

    Each cue specifies id, kind, value, box, image and optional source/target
    bindings. Each binding has side, slot and at least two independent anchors
    with box and image. These must show the explicit indicator-to-slot link
    and slot identity, not merely a nearby portrait. Profiles require separately
    reviewed layout geometry and binding semantics.
    """
    try:
        profile = Path(path).resolve(strict=True)
        raw = _read_limited(profile, MAX_PROFILE_BYTES)
        data = json.loads(raw.decode("utf8"), object_pairs_hook=_object,
                          parse_constant=_invalid_constant)
        root = _fields(data, {"schema", "cues"}, "combat profile")
        if root.get("schema") != "gil.combat-calibration.v1":
            raise CombatCueProfileError("Unsupported combat calibration schema")
        rows = root.get("cues")
        if not isinstance(rows, list) or not 1 <= len(rows) <= 96:
            raise CombatCueProfileError("Expected 1 to 96 combat cues")
        images = LocalImageReferences(profile.parent)
        result = []
        ids: set[str] = set()
        boxes: list[Box] = []
        for raw_row in rows:
            row = _fields(raw_row, {"id", "kind", "value", "box", "image", "source", "target"},
                          "combat cue")
            name, kind, value = (row.get(k) for k in ("id", "kind", "value"))
            if not isinstance(name, str) or not _NAME.fullmatch(name) or name in ids:
                raise CombatCueProfileError("Invalid or duplicate combat cue ID")
            if kind not in _KINDS:
                raise CombatCueProfileError("Invalid combat cue kind")
            if kind in ("damage_number", "healing_number"):
                if type(value) is not int or not 0 < value <= 99:
                    raise CombatCueProfileError("Combat number must be an integer from 1 to 99")
            elif not isinstance(value, str) or not _NAME.fullmatch(value):
                raise CombatCueProfileError("Invalid combat cue label")
            box = parse_box(row.get("box"))
            if any(box != other and boxes_overlap(box, other) for other in boxes):
                raise CombatCueProfileError("Different cue regions cannot overlap")
            boxes.append(box)
            ids.add(name)
            visual = _anchor({"box": list(box), "image": row.get("image")}, images)
            occupied = [box]
            target = _binding(row.get("target"), images, occupied)
            source = _binding(row.get("source"), images, occupied)
            result.append(CombatCueSpec(name, cast(CueKind, kind), value, visual, target, source))
        return tuple(result)
    except CombatCueProfileError:
        raise
    except (ItemProfileError, OSError, RuntimeError, UnicodeError, ValueError,
            RecursionError) as error:
        raise CombatCueProfileError(f"Invalid combat calibration: {error}") from error
