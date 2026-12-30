"""Temporal confirmation of absolute, slot-bound character observations."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Side = Literal["player", "opponent"]
Field = Literal["hp", "energy", "active", "aura", "aura_set"]
AURA_ELEMENTS = frozenset({"cryo", "hydro", "pyro", "electro", "dendro", "anemo", "geo"})


@dataclass(frozen=True)
class CharacterFact:
    side: Side
    slot: int
    field: Field
    value: int | str | tuple[str, ...]
    capacity: int | None = None

    def json_value(self) -> int | str | list[str]:
        """Keep immutable candidates internally and JSON arrays in evidence."""
        return list(self.value) if isinstance(self.value, tuple) else self.value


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
            if not 0 <= fact.slot < 3:
                continue
            if fact.field == "aura":
                if not isinstance(fact.value, str) or fact.value not in AURA_ELEMENTS:
                    continue
            elif fact.field == "aura_set":
                # Only a detector that positively establishes the complete
                # visible set may supply this fact. Missing samples are not ().
                if (
                    not isinstance(fact.value, tuple)
                    or any(not isinstance(v, str) or v not in AURA_ELEMENTS for v in fact.value)
                    or fact.value != tuple(sorted(set(fact.value)))
                ):
                    continue
            elif type(fact.value) is not int or fact.value < 0:
                continue
            if fact.field == "active" and fact.value != 1:
                continue
            if fact.capacity is not None and (
                fact.field != "energy"
                or type(fact.capacity) is not int
                or not 1 <= fact.capacity <= 3
                or not isinstance(fact.value, int)
                or fact.value > fact.capacity
            ):
                continue
            key = (fact.side, fact.field, -1 if fact.field == "active" else fact.slot)
            groups.setdefault(key, set()).add(fact)
        current = {next(iter(group)) for group in groups.values() if len(group) == 1}
        # Positive icons are independent observations. Multiple distinct
        # elements may coexist; they do not establish a complete set.
        for (_, field_name, _), group in groups.items():
            if field_name == "aura":
                current.update(group)
        # A complete set supersedes compatible positive-only evidence in
        # that sample. Contradictory or competing complete sets are not
        # resolved by choosing whichever detector happened to run first.
        for key, group in groups.items():
            side, field_name, slot = key
            if field_name != "aura_set":
                continue
            positives = groups.get((side, "aura", slot), set())
            if len(group) != 1:
                current.difference_update(positives)
                continue
            complete = next(iter(group))
            current.difference_update(positives)
            if isinstance(complete.value, tuple) and any(
                p.value not in complete.value for p in positives
            ):
                current.discard(complete)
        # An explicitly defeated slot, or a slot with conflicting HP,
        # cannot also contribute living-character facts in this sample.
        # Suppress those facts before temporal consensus, not only after
        # a zero-HP event has been recorded.
        blocked_slots = {
            (side, slot) for (side, field_name, slot), group in groups.items()
            if field_name == "hp" and (len(group) != 1 or any(f.value == 0 for f in group))
        }
        current = {
            fact for fact in current
            if fact.field == "hp" or (fact.side, fact.slot) not in blocked_slots
        }
        adjacent = (
            self.previous_at_ms is not None
            and at_ms - self.previous_at_ms <= self.max_gap_ms
        )
        confirmed = current & self.previous if adjacent else set()
        self.previous = current
        self.previous_at_ms = at_ms
        priority = {"hp": 0, "energy": 1, "aura_set": 2, "aura": 3, "active": 4}
        return tuple(sorted(
            confirmed, key=lambda fact: (priority[fact.field], fact.side, fact.slot, repr(fact.value))
        ))
