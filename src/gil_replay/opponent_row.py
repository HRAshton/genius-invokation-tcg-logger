"""Unbound visible PvE rows: preserve screen order, never invent identities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

OPPONENT_ROW_REGION = (225/772, 30/360, 550/772, 165/360)


@dataclass(frozen=True)
class OpponentRow:
    hp: tuple[int | None, ...]
    target: int | None

    @classmethod
    def from_observation(cls, observation: dict[str, Any]) -> OpponentRow | None:
        count = observation.get("count")
        hp = observation.get("foe")
        target = observation.get("enemy_target")
        # A shortened living row with explicit knockout slots belongs to
        # the stable three-slot adapter, not the unbound PvE row.
        if (
            type(count) is not int or count not in (1, 2, 4)
            or "living_slots" in observation
            or not isinstance(hp, list) or len(hp) != count
            or any(v is not None and (type(v) is not int or v < 0) for v in hp)
            or (target is not None and (type(target) is not int or not 0 <= target < count))
        ):
            return None
        if all(v is None for v in hp) and target is None:
            return None
        if target is not None and hp[target] == 0:
            return None
        return cls(tuple(hp), target)

    def as_dict(self) -> dict[str, Any]:
        return {"count": len(self.hp), "hp": list(self.hp), "target": self.target,
                "slot_basis": "visible_left_to_right", "identity_bound": False}


class OpponentRowTracker:
    """Confirm identical adjacent row snapshots without mapping their slots."""

    def __init__(self, max_gap_ms: int):
        self.max_gap_ms = max_gap_ms
        self.reset()

    def reset(self) -> None:
        self.previous: OpponentRow | None = None
        self.previous_at_ms: int | None = None
        self.last_emitted: OpponentRow | None = None

    def push(self, at_ms: int, row: OpponentRow | None) -> OpponentRow | None:
        if self.previous_at_ms is not None and at_ms <= self.previous_at_ms:
            return None
        adjacent = (self.previous_at_ms is not None
                    and at_ms - self.previous_at_ms <= self.max_gap_ms)
        confirmed = row is not None and adjacent and row == self.previous
        self.previous = row
        self.previous_at_ms = at_ms
        if not confirmed or row == self.last_emitted:
            return None
        self.last_emitted = row
        return row
