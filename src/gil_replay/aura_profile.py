"""Load explicit local full-strip aura calibrations. No layout is assumed."""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import numpy as np

from .aura_strip import AuraPosition, AuraStripCalibration
from .character_item_profile import (
    MAX_PROFILE_BYTES,
    ItemProfileError,
    LocalImageReferences,
    _fields,
    _invalid_constant,
    _object,
    _read_limited,
)
from .character_tracking import Side

AuraKey = tuple[Side, int, bool]  # side, zero-based slot, active versus standby


class AuraProfileError(ValueError):
    """Invalid or unreadable local aura calibration."""


def load_aura_profile(path: Path | str) -> dict[AuraKey, AuraStripCalibration]:
    """Load schema gil.aura-calibration.v1, with images relative to the file.

    Each strip declares side, slot, active, complete=true, expected_positions,
    and positions. A position has center=[x,y] and empty=[relative image paths].
    Empty images must be reviewed 21x21 RGB crops from the same layout.
    """
    try:
        profile = Path(path).resolve(strict=True)
        raw = _read_limited(profile, MAX_PROFILE_BYTES)
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_object,
                          parse_constant=_invalid_constant)
        root = _fields(data, {"schema", "strips"}, "aura profile")
        if root.get("schema") != "gil.aura-calibration.v1":
            raise AuraProfileError("Unsupported aura calibration schema")
        strips = root.get("strips")
        if not isinstance(strips, list) or not 1 <= len(strips) <= 12:
            raise AuraProfileError("Expected 1 to 12 aura strips")
        images = LocalImageReferences(profile.parent)
        result: dict[AuraKey, AuraStripCalibration] = {}
        for raw_strip in strips:
            strip = _fields(raw_strip, {"side", "slot", "active", "complete",
                                       "expected_positions", "positions"}, "aura strip")
            side, slot, active = (strip.get(k) for k in ("side", "slot", "active"))
            if (side not in ("player", "opponent") or type(slot) is not int or not 0 <= slot < 3
                    or type(active) is not bool or strip.get("complete") is not True):
                raise AuraProfileError("Strip requires a valid side, slot, active and complete=true")
            key: AuraKey = (cast(Side, side), slot, active)
            if key in result:
                raise AuraProfileError("Duplicate aura strip")
            count, positions = strip.get("expected_positions"), strip.get("positions")
            if (type(count) is not int or not 1 <= count <= 6 or not isinstance(positions, list)
                    or len(positions) != count):
                raise AuraProfileError("Expected 1 to 6 complete aura positions")
            centers: list[tuple[int, int]] = []
            loaded = []
            for raw_position in positions:
                position = _fields(raw_position, {"center", "empty"}, "aura position")
                center, refs = position.get("center"), position.get("empty")
                if (not isinstance(center, list) or len(center) != 2
                        or any(type(v) is not int for v in center)):
                    raise AuraProfileError("Expected integer center [x,y]")
                x, y = center
                if (not 11 <= x < 761 or not 11 <= y < 349
                        or any(abs(x-px) <= 20 and abs(y-py) <= 20 for px, py in centers)):
                    raise AuraProfileError("Aura positions overlap or are outside the frame")
                centers.append((x, y))
                if not isinstance(refs, list) or not 1 <= len(refs) <= 8:
                    raise AuraProfileError("Each position needs 1 to 8 empty references")
                patches = tuple(images.load(ref, (x-10, y-10, 21, 21)) for ref in refs)
                if any(not np.ptp(patch, axis=(0, 1)).any() for patch in patches):
                    raise AuraProfileError("Empty references must contain visual texture")
                loaded.append(AuraPosition(x, y, patches))
            result[key] = AuraStripCalibration(tuple(loaded), count, complete=True)
        return result
    except AuraProfileError:
        raise
    except (ItemProfileError, OSError, RuntimeError, UnicodeError, json.JSONDecodeError,
            RecursionError) as error:
        raise AuraProfileError(f"Invalid aura calibration: {error}") from error
