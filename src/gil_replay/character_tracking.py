"""Temporal confirmation of absolute, slot-bound character observations."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Side = Literal["player", "opponent"]
Field = Literal["hp", "energy", "active"]


@dataclass(frozen=True)
class CharacterFact:
    side: Side
    slot: int
    field: Field
    value: int


@dataclass
class CharacterStateTracker:
    """Confirm facts on two distinct, adjacent samples; never infer absence."""

    max_gap_ms: int
    previous_at_ms: int | None = None
    previous: set[CharacterFact] = field(default_factory=set)

    def reset_side(self, side: Side) -> None:
        self.previous = {fact for fact in self.previous if fact.side != side}

    def push(self, at_ms: int, facts: tuple[CharacterFact, ...]) -> tuple[CharacterFact, ...]:
        if self.previous_at_ms is not None and at_ms <= self.previous_at_ms:
            return ()
        groups: dict[tuple[Side, Field, int], set[CharacterFact]] = {}
        for fact in facts:
            if not 0 <= fact.slot < 3 or type(fact.value) is not int or fact.value < 0:
                continue
            if fact.field == "active" and fact.value != 1:
                continue
            key = (fact.side, fact.field, -1 if fact.field == "active" else fact.slot)
            groups.setdefault(key, set()).add(fact)
        current = {next(iter(group)) for group in groups.values() if len(group) == 1}
        adjacent = (
            self.previous_at_ms is not None
            and at_ms - self.previous_at_ms <= self.max_gap_ms
        )
        confirmed = current & self.previous if adjacent else set()
        self.previous = current
        self.previous_at_ms = at_ms
        return tuple(sorted(
            confirmed, key=lambda fact: (fact.field == "active", fact.side, fact.slot, fact.field)
        ))
