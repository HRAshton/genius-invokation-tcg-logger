"""Load explicit, local character-item calibration crops from a JSON profile.

Profiles contain geometry and local reference image paths only. They never
establish that a character slot is currently visible or correctly bound.
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path, PureWindowsPath
from typing import Any, cast

import numpy as np
from PIL import Image

from .character_item_vision import Box, CountRegion, ItemZone, count_mask
from .character_items import ItemKind
from .character_tracking import Side

MAX_PROFILE_BYTES = 256 * 1024
MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_TOTAL_IMAGE_BYTES = 32 * 1024 * 1024
MAX_TOTAL_PIXELS = 16 * 1024 * 1024
MAX_IMAGES = 256
MAX_ZONES = 48
_KEY = re.compile(r"[a-z][a-z0-9_]{0,47}\Z")
_CARD_ID = re.compile(r"[A-Za-z0-9_-]{1,80}\Z")


class ItemProfileError(ValueError):
    """Invalid or unreadable local calibration profile."""


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ItemProfileError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _fields(value: Any, allowed: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(key not in allowed for key in value):
        raise ItemProfileError(f"Invalid fields in {name}")
    return value


def parse_box(value: Any) -> Box:
    if (not isinstance(value, list) or len(value) != 4
            or any(type(v) is not int for v in value)):
        raise ItemProfileError("Box must contain four integers")
    x, y, w, h = value
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x+w > 772 or y+h > 360:
        raise ItemProfileError("Box must be inside the 772x360 reference frame")
    return x, y, w, h


def _read_limited(path: Path, limit: int) -> bytes:
    try:
        if not path.is_file():
            raise ItemProfileError(f"Not a regular file: {path.name}")
        with path.open("rb") as source:
            data = source.read(limit + 1)
    except OSError as error:
        raise ItemProfileError(f"Cannot read {path.name}: {error}") from error
    if len(data) > limit:
        raise ItemProfileError(f"File exceeds size limit: {path.name}")
    return data


class LocalImageReferences:
    """Bounded local RGB reference loader rooted at a resolved directory."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.cache: dict[Path, np.ndarray] = {}
        self.total = 0
        self.pixels = 0

    def load(self, value: Any, box: Box) -> np.ndarray:
        box = parse_box(list(box))
        if (not isinstance(value, str) or not value or len(value) > 240
                or "\x00" in value or ":" in value):
            raise ItemProfileError("Invalid reference image path")
        windows = PureWindowsPath(value)
        relative = Path(value.replace("\\", "/"))
        if (windows.drive or windows.root or relative.is_absolute()
                or ".." in relative.parts or not relative.parts):
            raise ItemProfileError("Reference image must be a relative path without '..'")
        try:
            path = (self.root / relative).resolve(strict=True)
            if not path.is_relative_to(self.root):
                raise ItemProfileError("Reference image escapes profile directory")
        except (OSError, RuntimeError) as error:
            raise ItemProfileError(f"Cannot resolve reference image: {value}") from error
        expected = (box[2], box[3])
        if path in self.cache:
            image = self.cache[path]
            if image.shape[:2] != (expected[1], expected[0]):
                raise ItemProfileError("Reference dimensions do not match box")
            return image
        if len(self.cache) >= MAX_IMAGES:
            raise ItemProfileError("Too many reference images")
        data = _read_limited(path, MAX_IMAGE_BYTES)
        self.total += len(data)
        if self.total > MAX_TOTAL_IMAGE_BYTES:
            raise ItemProfileError("Reference images exceed total size limit")
        self.pixels += expected[0] * expected[1]
        if self.pixels > MAX_TOTAL_PIXELS:
            raise ItemProfileError("Reference images exceed decoded pixel limit")
        try:
            with Image.open(io.BytesIO(data), formats=("PNG", "JPEG")) as source:
                if source.size != expected:
                    raise ItemProfileError("Reference dimensions do not match box")
                image = np.array(source.convert("RGB"), dtype=np.uint8)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise ItemProfileError(f"Invalid reference image: {value}") from error
        image.flags.writeable = False
        self.cache[path] = image
        return image


def _counts(value: Any, images: LocalImageReferences) -> CountRegion | None:
    if value is None:
        return None
    row = _fields(value, {"box", "references", "digits"}, "count region")
    box = parse_box(row.get("box"))
    if "digits" in row:
        if "references" in row:
            raise ItemProfileError("Choose references or digits for a count region")
        config = _fields(row["digits"], {"templates", "threshold", "bright",
                                         "min_score", "min_margin"}, "digit profile")
        threshold, bright = config.get("threshold"), config.get("bright")
        score, margin = config.get("min_score"), config.get("min_margin")
        if (type(threshold) is not int or not 0 <= threshold <= 255 or type(bright) is not bool
                or not isinstance(score, int | float) or isinstance(score, bool) or not 0 <= score <= 1
                or not isinstance(margin, int | float) or isinstance(margin, bool) or not 0 < margin <= 1):
            raise ItemProfileError("Invalid digit profile thresholds")
        templates = config.get("templates")
        if not isinstance(templates, dict) or set(templates) != set("0123456789"):
            raise ItemProfileError("Expected templates for all ten digits")
        masks = {}
        for digit, paths in templates.items():
            if not re.fullmatch(r"[0-9]", digit) or not isinstance(paths, list) or not 1 <= len(paths) <= 4:
                raise ItemProfileError("Invalid digit templates")
            masks[int(digit)] = [count_mask(images.load(path, box), threshold, bright)
                                 for path in paths]
        return CountRegion(box, {}, masks, threshold, bright, float(score), float(margin))
    references = row.get("references")
    if not isinstance(references, dict) or not 1 <= len(references) <= 100:
        raise ItemProfileError("Count references must be a nonempty object")
    result: dict[int, np.ndarray] = {}
    for key, path in references.items():
        if not isinstance(key, str) or not re.fullmatch(r"0|[1-9][0-9]?", key):
            raise ItemProfileError("Count reference keys must be integers from 0 to 99")
        result[int(key)] = images.load(path, box)
    return CountRegion(box, result)


def load_item_profile(path: Path | str) -> tuple[ItemZone, ...]:
    """Load a bounded schema-v1 profile. Image paths are relative to the profile.

    Each zone declares side, zero-based slot, kind, key and box [x,y,w,h].
    Optional empty/occupied fields point to exact-size RGB reference crops.
    Optional shield/uses regions contain a box and count-to-image references.
    """
    try:
        profile = Path(path).resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ItemProfileError("Cannot resolve profile path") from error
    raw = _read_limited(profile, MAX_PROFILE_BYTES)
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_object,
                          parse_constant=lambda value: _invalid_constant(value))
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise ItemProfileError("Invalid UTF-8 JSON profile") from error
    root = _fields(data, {"schema_version", "zones"}, "profile")
    if type(root.get("schema_version")) is not int or root["schema_version"] != 1:
        raise ItemProfileError("Unsupported item profile schema_version")
    zones = root.get("zones")
    if not isinstance(zones, list) or not 1 <= len(zones) <= MAX_ZONES:
        raise ItemProfileError("Profile must contain 1 to 48 zones")
    images = LocalImageReferences(profile.parent)
    result = []
    locations = set()
    for raw_zone in zones:
        row = _fields(raw_zone, {"side", "slot", "kind", "key", "box", "empty", "occupied",
                                 "card_box", "allowed_card_ids", "shield", "uses",
                                 "required_active_slot"}, "zone")
        side, slot, kind, key = (row.get(k) for k in ("side", "slot", "kind", "key"))
        if side not in ("player", "opponent") or type(slot) is not int or not 0 <= slot < 3:
            raise ItemProfileError("Invalid side or character slot")
        if (kind not in ("weapon", "artifact", "status") or not isinstance(key, str)
                or not _KEY.fullmatch(key) or (kind != "status" and key != kind)):
            raise ItemProfileError("Invalid item kind or key")
        active = row.get("required_active_slot")
        if type(active) is not int or not 0 <= active < 3:
            raise ItemProfileError("required_active_slot must be a zero-based character slot")
        location = (side, slot, kind, key, active)
        if location in locations:
            raise ItemProfileError("Duplicate item location")
        locations.add(location)
        box = parse_box(row.get("box"))
        empty = images.load(row["empty"], box) if row.get("empty") is not None else None
        occupied = images.load(row["occupied"], box) if row.get("occupied") is not None else None
        if empty is None and occupied is None:
            raise ItemProfileError("Zone requires an empty or occupied reference")
        card_box = parse_box(row["card_box"]) if row.get("card_box") is not None else None
        ids = row.get("allowed_card_ids", [])
        if (not isinstance(ids, list) or len(ids) > 512
                or any(not isinstance(v, str) or not _CARD_ID.fullmatch(v) for v in ids)
                or len(set(ids)) != len(ids)):
            raise ItemProfileError("Invalid allowed_card_ids")
        if (card_box is not None or ids) and (kind == "status" or not card_box or not ids):
            raise ItemProfileError("Equipment artwork requires both card_box and allowed_card_ids")
        result.append(ItemZone(cast(Side, side), slot, cast(ItemKind, kind), key, box,
                               empty, occupied, card_box, frozenset(ids),
                               _counts(row.get("shield"), images), _counts(row.get("uses"), images),
                               active))
    return tuple(result)


def _invalid_constant(value: str) -> Any:
    raise ItemProfileError(f"Invalid JSON constant: {value}")
