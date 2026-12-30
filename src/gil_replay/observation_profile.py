"""Load explicitly supplied, local visual calibration for passive observers.

The JSON profile references cropped RGB PNGs relative to its own directory.
Profiles do not prove real-world accuracy; their source frames must be reviewed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .character_item_profile import LocalImageReferences, parse_box
from .detail_panels import PanelAnchor, PanelField, PanelKind, PanelSpec, PanelTarget, _overlaps
from .field_objects import Zone
from .field_tracking import FieldKind, FieldSide, FieldSlot


@dataclass(frozen=True)
class ObservationProfile:
    panels: tuple[PanelSpec, ...]
    zones: dict[FieldSlot, Zone]


def _list(value: Any, limit: int = 256) -> list[Any]:
    if not isinstance(value, list) or len(value) > limit:
        raise ValueError(f"Expected a calibration list with at most {limit} entries")
    return value


def _keys(row: Any, allowed: set[str]) -> None:
    if not isinstance(row, dict) or set(row) - allowed:
        raise ValueError("Invalid calibration object or unknown keys")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate calibration key: {key}")
        result[key] = value
    return result


def _anchor(images: LocalImageReferences, row: Any) -> PanelAnchor:
    _keys(row, {"box", "image"})
    box = parse_box(row.get("box"))
    return PanelAnchor(box, images.load(row.get("image"), box))


def load_observation_profile(path: Path) -> ObservationProfile:
    """Read and validate a local profile. Invalid data raises ValueError/OSError."""
    path = path.resolve(strict=True)
    if not path.is_file() or path.stat().st_size > 256 * 1024:
        raise ValueError("Calibration profile too large")
    def invalid_constant(value: str) -> None:
        raise ValueError(f"Invalid JSON constant: {value}")

    with path.open("rb") as source:
        raw = source.read(256 * 1024 + 1)
    if len(raw) > 256 * 1024:
        raise ValueError("Calibration profile too large")
    try:
        data = json.loads(raw.decode("utf8"), object_pairs_hook=_unique_keys,
                          parse_constant=invalid_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError("Invalid calibration JSON") from error
    if not isinstance(data, dict) or data.get("schema") != "gil.observation-calibration.v1":
        raise ValueError("Unsupported observation calibration schema")
    _keys(data, {"schema", "panels", "zones"})
    if not isinstance(data.get("panels", []), list) or not isinstance(data.get("zones", []), list):
        raise ValueError("Panels and zones must be lists")
    images = LocalImageReferences(path.parent)
    panels = []
    for row in _list(data.get("panels", []), 32):
        _keys(row, {"kind", "anchors", "fields", "target", "target_anchor", "art_box"})
        if not isinstance(row, dict) or row.get("kind") not in (
            "character", "support", "effect", "action", "skill", "card"
        ):
            raise ValueError("Invalid panel kind")
        anchors = tuple(_anchor(images, item) for item in _list(row.get("anchors", []), 8))
        if not any(not _overlaps(a.box, b.box) for i, a in enumerate(anchors) for b in anchors[i+1:]):
            raise ValueError("Panel requires two nonoverlapping chrome anchors")
        fields = []
        for field in _list(row.get("fields", []), 32):
            _keys(field, {"name", "box", "templates"})
            if not isinstance(field, dict) or field.get("name") not in (
                "hp", "energy", "status", "equipment", "cost", "duration", "uses"
            ):
                raise ValueError("Invalid panel field")
            box = parse_box(field.get("box"))
            templates = []
            seen_values: set[int | str] = set()
            for template in _list(field.get("templates", []), 64):
                _keys(template, {"value", "image"})
                if not isinstance(template, dict):
                    raise ValueError("Invalid field template")
                value = template.get("value")
                numeric = field["name"] in ("hp", "energy", "cost", "duration", "uses")
                if not (type(value) is int and 0 <= value <= 999 if numeric else
                        isinstance(value, str) and 0 < len(value) <= 128):
                    raise ValueError("Invalid field value")
                value = cast(int | str, value)
                if value in seen_values:
                    raise ValueError("Duplicate field template value")
                seen_values.add(value)
                templates.append((value, images.load(template.get("image"), box)))
            fields.append(PanelField(field["name"], box, tuple(templates)))
        target = None
        target_anchor = None
        if row.get("target") is not None or row.get("target_anchor") is not None:
            target_row = row.get("target")
            _keys(target_row, {"side", "kind", "slot"})
            if (not isinstance(target_row, dict) or target_row.get("side") not in ("player", "opponent")
                    or target_row.get("kind") not in (
                        "character", "support", "summon", "combat_status", "card", "skill"
                    ) or type(target_row.get("slot")) is not int or target_row["slot"] < 0):
                raise ValueError("Invalid panel target")
            if target_row["kind"] == "character" and target_row["slot"] >= 3:
                raise ValueError("Character target slot must be 0, 1 or 2")
            target = PanelTarget(target_row["side"], target_row["kind"], target_row["slot"])
            target_anchor = _anchor(images, row.get("target_anchor"))
            if any(_overlaps(target_anchor.box, a.box) for a in anchors):
                raise ValueError("Panel target anchor must be independent of chrome anchors")
        art_box = parse_box(row["art_box"]) if row.get("art_box") is not None else None
        panels.append(PanelSpec(cast(PanelKind, row["kind"]), anchors, tuple(fields), art_box,
                                target, target_anchor))
    zones = {}
    for row in _list(data.get("zones", [])):
        _keys(row, {"side", "kind", "slot", "box", "empty", "occupied"})
        if (not isinstance(row, dict) or row.get("side") not in ("player", "opponent")
                or row.get("kind") not in ("support", "summon", "combat_status")
                or type(row.get("slot")) is not int or row["slot"] < 0):
            raise ValueError("Invalid field zone")
        key = FieldSlot(cast(FieldSide, row["side"]), cast(FieldKind, row["kind"]), row["slot"])
        if key in zones:
            raise ValueError("Duplicate field slot")
        box = parse_box(row.get("box"))
        empty = images.load(row["empty"], box) if row.get("empty") is not None else None
        occupied = (images.load(row["occupied"], box)
                    if row.get("occupied") is not None else None)
        if empty is None and occupied is None:
            raise ValueError("Field zone requires an empty or occupied reference")
        zones[key] = Zone(key.side, key.kind, box, empty, occupied)
    return ObservationProfile(tuple(panels), zones)
