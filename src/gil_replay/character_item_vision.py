"""Read explicitly calibrated character item regions from RGB frames.

No default geometry or references are assumed. A zone must be bound to a
verified character slot by the caller; an unbound zone cannot identify a target.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .card_vision import match_face
from .catalog import CardCatalog
from .character_items import ItemKind, ItemObservation
from .character_tracking import Side
from .digit_reader import read_masked_number
from .field_objects import Zone, _matches, observe_zones
from .phone_widgets import valid

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class CountRegion:
    box: Box
    references: dict[int, np.ndarray]
    digit_masks: dict[int, list[np.ndarray]] | None = None
    threshold: int = 200
    bright: bool = True
    min_score: float = .8
    min_margin: float = .05


def count_mask(tile: np.ndarray, threshold: int, bright: bool) -> np.ndarray:
    import cv2

    gray = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
    return ((gray >= threshold) if bright else (gray <= threshold)).astype(np.uint8) * 255


@dataclass(frozen=True)
class ItemZone:
    side: Side
    slot: int | None
    kind: ItemKind
    key: str
    box: Box
    empty: np.ndarray | None = None
    occupied: np.ndarray | None = None
    card_box: Box | None = None
    allowed_card_ids: frozenset[str] = frozenset()
    shield: CountRegion | None = None
    uses: CountRegion | None = None
    required_active_slot: int | None = None


def _count(frame: np.ndarray, region: CountRegion | None) -> int | None:
    if region is None:
        return None
    x, y, w, h = region.box
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x+w > 772 or y+h > 360:
        return None
    tile = frame[y:y+h, x:x+w]
    if region.digit_masks is not None:
        reading = read_masked_number(count_mask(tile, region.threshold, region.bright),
                                      region.digit_masks, min_score=region.min_score,
                                      min_margin=region.min_margin)
        return reading.value
    counts = [n for n, ref in region.references.items()
              if type(n) is int and n >= 0 and _matches(tile, ref)]
    return counts[0] if len(counts) == 1 else None


def observe_character_items(
    frame: np.ndarray, zones: tuple[ItemZone, ...], *,
    catalog: CardCatalog | None = None,
    artwork_catalog: dict[str, dict[str, Any]] | None = None,
    faces: dict[str, np.ndarray] | None = None,
    active_slots: Mapping[Side, int] | None = None,
) -> tuple[ItemObservation, ...]:
    """Observe calibrated zones independently; unmatched evidence stays unknown.

    The allowed IDs are supplied by the calibration for the equipment category.
    Artwork identity additionally requires a matching entry in the live catalog.
    """
    if not valid(frame):
        return ()
    zones = tuple(z for z in zones if z.required_active_slot is None or (
        active_slots is not None and type(active_slots.get(z.side)) is int
        and active_slots.get(z.side) == z.required_active_slot
    ))
    regions = tuple(Zone(z.side, z.kind, z.box, z.empty, z.occupied) for z in zones)
    rows = observe_zones(frame, regions)
    result = []
    for zone, row in zip(zones, rows, strict=True):
        present = {"empty": False, "occupied": True}.get(row["state"])
        card_id = None
        if (present is True and zone.kind in ("weapon", "artifact") and zone.card_box
                and zone.allowed_card_ids and catalog and artwork_catalog and faces):
            x, y, w, h = zone.card_box
            if x >= 0 and y >= 0 and w > 0 and h > 0 and x+w <= 772 and y+h <= 360:
                match = match_face(frame, zone.card_box, artwork_catalog, faces,
                                   allowed=zone.allowed_card_ids)
                if match:
                    candidate = str(match["id"])
                    record = catalog.cards.get(candidate)
                    if candidate in zone.allowed_card_ids and record and record.card_type == "equipment":
                        card_id = candidate
        result.append(ItemObservation(
            zone.side, zone.slot, zone.kind, zone.key, present, card_id,
            _count(frame, zone.shield) if present else None,
            _count(frame, zone.uses) if present else None,
        ))
    return tuple(result)
