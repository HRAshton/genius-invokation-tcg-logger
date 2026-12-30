"""Passive, calibrated detail-panel observations.

Panel visibility and identity are separate from target binding. A host may
provide calibrated anchors from its own recordings. Without those anchors only
the existing character/card panel chrome can be recognized, and a generic
card panel remains unclassified. Opening a panel is never a game action.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .phone_screens import calibrated_regions_match
from .phone_widgets import card_panel, character_detail_panel, valid

if TYPE_CHECKING:
    from .visual_identity import CatalogVisualMatcher

Box = tuple[int, int, int, int]
PanelKind = Literal["character", "support", "effect", "action", "skill", "card"]
PanelValue = int | str


@dataclass(frozen=True)
class PanelAnchor:
    box: Box
    image: np.ndarray


@dataclass(frozen=True)
class PanelField:
    """A calibrated visible field, e.g. HP, energy, cost or remaining uses."""

    name: Literal["hp", "energy", "status", "equipment", "cost", "duration", "uses"]
    box: Box
    templates: tuple[tuple[PanelValue, np.ndarray], ...]


@dataclass(frozen=True)
class PanelTarget:
    side: Literal["player", "opponent"]
    kind: Literal["character", "support", "summon", "combat_status", "card", "skill"]
    slot: int


@dataclass(frozen=True)
class PanelSpec:
    """Anchors must identify panel chrome, never just its localized text.

    A target is usable only when its independent target anchor also matches.
    The optional art box follows card_vision.match_face's full-card geometry.
    """

    kind: PanelKind
    anchors: tuple[PanelAnchor, ...]
    fields: tuple[PanelField, ...] = ()
    art_box: Box | None = None
    target: PanelTarget | None = None
    target_anchor: PanelAnchor | None = None


@dataclass(frozen=True)
class PanelObservation:
    kind: PanelKind
    target: PanelTarget | None = None
    card_id: int | str | None = None
    fields: tuple[tuple[str, PanelValue], ...] = ()


@dataclass
class PanelTracker:
    """Confirm panel contents across adjacent frames; closure emits no action."""

    max_gap_ms: int
    _at_ms: int | None = None
    _previous: PanelObservation | None = None
    _emitted: PanelObservation | None = None

    def push(self, at_ms: int, observation: PanelObservation | None) -> PanelObservation | None:
        if self._at_ms is not None and at_ms <= self._at_ms:
            return None
        adjacent = self._at_ms is not None and at_ms - self._at_ms <= self.max_gap_ms
        confirmed = observation if adjacent and observation == self._previous else None
        self._at_ms, self._previous = at_ms, observation
        if observation is None or not adjacent:
            self._emitted = None
        if confirmed is not None and confirmed != self._emitted:
            self._emitted = confirmed
            return confirmed
        return None


def _matches(frame: np.ndarray, anchors: tuple[PanelAnchor, ...]) -> bool:
    if not anchors:
        return False
    for anchor in anchors:
        x, y, w, h = anchor.box
        if (x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > 772 or y + h > 360
                or not isinstance(anchor.image, np.ndarray) or anchor.image.shape != (h, w, 3)
                or anchor.image.dtype != np.uint8):
            return False
    return bool(calibrated_regions_match(frame, [(a.box, a.image) for a in anchors]))


def _overlaps(a: Box, b: Box) -> bool:
    x, y, w, h = a
    bx, by, bw, bh = b
    return x < bx + bw and bx < x + w and y < by + bh and by < y + h


def observe_panel(
    frame: np.ndarray, specs: tuple[PanelSpec, ...] = (), *,
    catalog: dict[Any, Any] | None = None, faces: dict[Any, np.ndarray] | None = None,
    visual_matcher: CatalogVisualMatcher | None = None,
) -> PanelObservation | None:
    """Read one visible panel, abstaining on ambiguous classifications.

    Field values require a unique calibrated match. An unverified target is
    deliberately omitted even if the panel and its contents are recognizable.
    """
    if not valid(frame):
        return None
    matches = [spec for spec in specs if any(
        not _overlaps(a.box, b.box) for i, a in enumerate(spec.anchors) for b in spec.anchors[i+1:]
    )
               and _matches(frame, spec.anchors)]
    if len(matches) > 1:
        return None
    if not matches:
        if character_detail_panel(frame):
            return PanelObservation("character")
        if card_panel(frame):
            return PanelObservation("card")
        return None
    spec = matches[0]
    target = (spec.target if spec.target is not None and spec.target.slot >= 0
              and (spec.target.kind != "character" or spec.target.slot < 3)
              and spec.target_anchor is not None
              and all(not _overlaps(spec.target_anchor.box, a.box) for a in spec.anchors)
              and _matches(frame, (spec.target_anchor,))
              else None)
    values: dict[str, set[PanelValue]] = {}
    for field in spec.fields:
        candidates: set[PanelValue] = set()
        for value, image in field.templates:
            if _matches(frame, (PanelAnchor(field.box, image),)):
                candidates.add(value)
        if len(candidates) == 1:
            values.setdefault(field.name, set()).update(candidates)
    fields = tuple(sorted(
        ((name, value) for name, choices in values.items()
         if len(choices) == 1 or name in ("status", "equipment") for value in choices),
        key=lambda item: (item[0], str(item[1])),
    ))
    card_id = None
    if spec.art_box is not None and catalog is not None and faces is not None:
        from .card_vision import match_face

        match = match_face(frame, spec.art_box, catalog, faces)
        if match:
            card_id = match["id"]
    elif spec.art_box is not None and visual_matcher is not None:
        x, y, w, h = spec.art_box
        if x >= 0 and y >= 0 and w > 0 and h > 0 and x+w <= 772 and y+h <= 360:
            kind = "character" if spec.kind == "character" else "skill" if spec.kind == "skill" else "card"
            candidate = visual_matcher.match(frame[y:y+h, x:x+w], entity_kind=kind)
            if candidate:
                card_id = candidate.entity_id
    return PanelObservation(spec.kind, target, card_id, fields)
