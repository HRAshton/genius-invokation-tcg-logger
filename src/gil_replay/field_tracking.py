"""Conservative temporal tracking of publicly visible field objects.

Slots are visual locations, not permanent object IDs. Unknown observations
never establish removal. The caller must gate the adapter on a visible board.
"""
from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from .field_objects import Zone, observe_zones

FieldSide = Literal["player", "opponent"]
FieldKind = Literal["support", "summon", "combat_status"]
ChangeKind = Literal["appeared", "removed", "replaced", "updated"]


@dataclass(frozen=True, order=True)
class FieldSlot:
    side: FieldSide
    kind: FieldKind
    slot: int


@dataclass(frozen=True)
class FieldFact:
    key: FieldSlot
    present: bool | None
    card_id: int | None = None
    uses: int | None = None
    visual_key: str | None = None


@dataclass(frozen=True)
class FieldUpdate:
    key: FieldSlot
    kind: ChangeKind
    before: FieldFact | None
    after: FieldFact


def fuse_field_facts(facts: tuple[FieldFact, ...]) -> tuple[FieldFact, ...]:
    """Combine compatible independent evidence; retain conflicts for abstention."""
    groups: dict[FieldSlot, set[FieldFact]] = {}
    for fact in facts:
        groups.setdefault(fact.key, set()).add(fact)
    result = []
    for key, group in sorted(groups.items()):
        values = [{getattr(fact, name) for fact in group if getattr(fact, name) is not None}
                  for name in ("present", "card_id", "uses", "visual_key")]
        if any(len(v) > 1 for v in values):
            result.extend(sorted(group, key=repr))
        else:
            present, card, uses, visual = (next(iter(v)) if v else None for v in values)
            result.append(FieldFact(key, present, card, uses, visual))
    return tuple(result)


@dataclass
class FieldTracker:
    """Confirm each readable field on adjacent samples without inferring causes."""

    max_gap_ms: int
    state: dict[FieldSlot, FieldFact] = field(default_factory=dict)
    _previous: dict[FieldSlot, FieldFact] = field(default_factory=dict)
    _at_ms: int | None = None

    def reset(self) -> None:
        self.state.clear()
        self._previous.clear()
        self._at_ms = None

    def break_continuity(self) -> None:
        """Require new samples after a boundary while retaining known objects."""
        self._previous.clear()
        self._at_ms = None

    def push(self, at_ms: int, facts: tuple[FieldFact, ...]) -> tuple[FieldUpdate, ...]:
        if self._at_ms is not None and at_ms <= self._at_ms:
            return ()
        adjacent = self._at_ms is not None and at_ms - self._at_ms <= self.max_gap_ms
        grouped: dict[FieldSlot, set[FieldFact]] = {}
        for fact in facts:
            if (fact.key.side not in ("player", "opponent")
                    or fact.key.kind not in ("support", "summon", "combat_status")
                    or type(fact.key.slot) is not int or fact.key.slot < 0
                    or fact.present is not None and type(fact.present) is not bool
                    or fact.card_id is not None and (type(fact.card_id) is not int or fact.card_id < 0)
                    or fact.uses is not None and (type(fact.uses) is not int or fact.uses < 0)
                    or fact.visual_key is not None and not fact.visual_key
                    or fact.present is not True and any(
                        v is not None for v in (fact.card_id, fact.uses, fact.visual_key))):
                continue
            grouped.setdefault(fact.key, set()).add(fact)
        current = {key: next(iter(values)) for key, values in grouped.items() if len(values) == 1}
        changes: list[FieldUpdate] = []
        if adjacent:
            for key, fact in sorted(current.items()):
                previous = self._previous.get(key)
                if previous is None or fact.present is None or fact.present != previous.present:
                    continue
                old = self.state.get(key)
                if fact.present is False:
                    new = FieldFact(key, False)
                    if old is None or old.present is not False:
                        self.state[key] = new
                        if old is not None and old.present:
                            changes.append(FieldUpdate(key, "removed", old, new))
                    continue
                # A field must agree in both frames. Missing values retain
                # previously confirmed knowledge unless replacement is proven.
                card = fact.card_id if fact.card_id == previous.card_id else None
                uses = fact.uses if fact.uses == previous.uses else None
                visual = fact.visual_key if fact.visual_key == previous.visual_key else None
                new = FieldFact(key, True, card, uses, visual)
                replaced = old is not None and old.present is True and (
                    card is not None and old.card_id is not None and card != old.card_id
                    or visual is not None and old.visual_key is not None and visual != old.visual_key
                )
                if old is not None and old.present is True and not replaced:
                    # An unreadable or not-yet-confirmed replacement cannot
                    # change counters on a previously identified object.
                    pending_identity = (
                        old.card_id is not None and fact.card_id is not None
                        and fact.card_id != old.card_id and card is None
                        or old.visual_key is not None and fact.visual_key is not None
                        and fact.visual_key != old.visual_key and visual is None
                    )
                    if pending_identity:
                        continue
                    identified = (card is not None and card == old.card_id
                                  or visual is not None and visual == old.visual_key)
                    if (old.card_id is not None or old.visual_key is not None) and not identified:
                        uses = None
                    new = replace(new, card_id=card if card is not None else old.card_id,
                                  uses=uses if uses is not None else old.uses,
                                  visual_key=visual if visual is not None else old.visual_key)
                if new != old:
                    self.state[key] = new
                    kind: ChangeKind = ("replaced" if replaced else "appeared"
                                        if old is None or old.present is not True else "updated")
                    changes.append(FieldUpdate(key, kind, old, new))
        self._previous = current
        self._at_ms = at_ms
        return tuple(changes)


def observe_phone_field(
    frame: np.ndarray, *, board_verified: bool, catalog_support: bool = False,
) -> tuple[FieldFact, ...]:
    """Read existing phone support/summon regions on a verified board.

    Unknown art is omitted. Empty board patches are positive empty evidence.
    Existing summon names are visual keys, not catalog IDs.
    """
    if not board_verified:
        return ()
    from .phone_objects import read_slots, read_support_slots

    rows = read_slots(frame)
    support_ids = None
    if catalog_support:
        from .catalog import CatalogError

        # Installed packages need not have a local artwork snapshot.
        with suppress(CatalogError):
            support_ids = read_support_slots(frame)
    result = []
    for (side, kind, slot), (name, uses) in rows.items():
        card = (support_ids[side][slot - 1] if support_ids is not None and kind == "support"
                else None)
        if (name == "empty" and isinstance(card, int)
                or card == "empty" and name not in (None, "empty")):
            continue
        key = FieldSlot("player" if side == "ours" else "opponent",
                        "support" if kind == "support" else "summon", slot - 1)
        if name is None and not isinstance(card, int) and card != "empty":
            continue
        result.append(FieldFact(key, name != "empty" and card != "empty",
                                card_id=card if isinstance(card, int) else None, uses=uses,
                                visual_key=None if name == "empty" else name))
    return tuple(result)


def observe_calibrated_zones(
    frame: np.ndarray, zones: dict[FieldSlot, Zone], *, board_verified: bool,
) -> tuple[FieldFact, ...]:
    """Read caller-calibrated zones, including team statuses.

    An occupied reference proves presence only. No catalog ID is inferred.
    """
    if not board_verified:
        return ()
    result = []
    for key, zone in zones.items():
        if key.side != zone.side or key.kind != zone.kind:
            continue
        row = observe_zones(frame, (zone,))[0]
        if row["state"] in ("empty", "occupied"):
            result.append(FieldFact(key, row["state"] == "occupied"))
    return tuple(result)
