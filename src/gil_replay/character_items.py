"""Conservative, slot-bound equipment and character-status observations.

The tracker never interprets a missing sample as removal. Callers must supply
positive evidence of presence or absence for the specified character slot.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

from .character_tracking import Side

ItemKind = Literal["weapon", "artifact", "status"]


@dataclass(frozen=True)
class ItemObservation:
    side: Side
    slot: int | None
    kind: ItemKind
    key: str
    present: bool | None
    card_id: str | None = None
    shield: int | None = None
    uses: int | None = None

    @property
    def location(self) -> tuple[Side, int | None, ItemKind, str]:
        return self.side, self.slot, self.kind, self.key


@dataclass(frozen=True)
class ItemChange:
    before: ItemObservation | None
    after: ItemObservation

    def replay_payload(self, player_id: str, character_id: str) -> dict[str, Any]:
        """Use the existing v4 character status collection with namespaced IDs.

        The caller supplies the verified player and character binding. This is
        an absolute observation, with no inferred play, transfer or cause.
        """
        item = self.after
        prefix = "status" if item.kind == "status" else "equipment"
        payload: dict[str, Any] = {
            "player_id": player_id, "character_id": character_id,
            "id": f"{prefix}:{item.key}",
        }
        if item.present is False:
            payload["removed"] = True
        else:
            payload["value"] = {
                "kind": item.kind, "key": item.key, "present": True,
                "card_id": item.card_id, "shield": item.shield, "uses": item.uses,
            }
        return payload


class CharacterItemTracker:
    """Confirm adjacent samples independently for each bound item location."""

    def __init__(self, max_gap_ms: int):
        if max_gap_ms <= 0:
            raise ValueError("max_gap_ms must be positive")
        self.max_gap_ms = max_gap_ms
        self.previous_at_ms: int | None = None
        self.previous: dict[tuple[Side, int | None, ItemKind, str], ItemObservation] = {}
        self.state: dict[tuple[Side, int | None, ItemKind, str], ItemObservation] = {}

    def reset_side(self, side: Side) -> None:
        self.previous = {k: v for k, v in self.previous.items() if k[0] != side}
        self.state = {k: v for k, v in self.state.items() if k[0] != side}

    def push(self, at_ms: int, observations: tuple[ItemObservation, ...]) -> tuple[ItemChange, ...]:
        if self.previous_at_ms is not None and at_ms <= self.previous_at_ms:
            return ()
        adjacent = (self.previous_at_ms is not None
                    and at_ms - self.previous_at_ms <= self.max_gap_ms)
        current: dict[tuple[Side, int | None, ItemKind, str], ItemObservation] = {}
        conflicts = set()
        for item in observations:
            if (item.side not in ("player", "opponent") or type(item.slot) is not int
                    or not 0 <= item.slot < 3 or item.kind not in ("weapon", "artifact", "status")
                    or not item.key or item.present is None or type(item.present) is not bool
                    or any(v is not None and (type(v) is not int or v < 0)
                           for v in (item.shield, item.uses))
                    or (item.kind != "status" and item.key != item.kind)
                    or (item.card_id is not None and not item.card_id)):
                continue
            if item.present is False:
                item = replace(item, card_id=None, shield=None, uses=None)
            key = item.location
            if key in current and current[key] != item:
                conflicts.add(key)
            current[key] = item
        for key in conflicts:
            current.pop(key, None)
        changes = []
        for key, item in sorted(current.items(), key=lambda pair: repr(pair[0])):
            prior = self.previous.get(key) if adjacent else None
            if prior is None or prior.present != item.present:
                continue
            old = self.state.get(key)
            if not item.present:
                if old is not None:
                    del self.state[key]
                    changes.append(ItemChange(old, item))
                continue
            card_id = item.card_id if item.card_id == prior.card_id else None
            shield = item.shield if item.shield == prior.shield else None
            uses = item.uses if item.uses == prior.uses else None
            # Do not attach counters to an old identity while a different
            # identity is still being confirmed, or while it is unreadable.
            if old and old.card_id and item.card_id != old.card_id and card_id is None:
                continue
            # A confirmed replacement invalidates counters belonging to the old card.
            replaced = bool(old and old.card_id and card_id and old.card_id != card_id)
            base = None if replaced else old
            new = replace(item, card_id=card_id or (base.card_id if base else None),
                          shield=shield if shield is not None else (base.shield if base else None),
                          uses=uses if uses is not None else (base.uses if base else None))
            if old != new:
                self.state[key] = new
                changes.append(ItemChange(old, new))
        self.previous_at_ms, self.previous = at_ms, current
        return tuple(changes)
