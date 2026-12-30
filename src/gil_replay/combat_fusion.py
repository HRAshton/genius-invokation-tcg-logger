"""Conservative context for confirmed observations, without causal inference.

This module never changes Replay state. Callers provide already persisted
observation IDs and explicitly bound targets. Temporal proximity alone does
not bind an action, source, or target.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

EvidenceKind = Literal[
    "field", "panel", "card", "skill", "reaction", "damage_number",
    "healing_number", "shield", "charges",
]
Target = tuple[str, str]  # player ID and stable character ID


@dataclass(frozen=True)
class CombatEvidence:
    """An existing Replay observation with an independently known target."""

    observation_id: str
    at_ms: int
    kind: EvidenceKind
    target: Target | None = None


class EvidenceFusion:
    """Bounded context index. Returned links indicate context, never cause."""

    def __init__(self, window_ms: int = 750, capacity: int = 256) -> None:
        if window_ms < 0 or capacity < 1:
            raise ValueError("Invalid fusion window or capacity")
        self.window_ms = window_ms
        self._items: deque[CombatEvidence] = deque(maxlen=capacity)

    def remember(self, evidence: CombatEvidence) -> None:
        if not evidence.observation_id or evidence.at_ms < 0:
            raise ValueError("Invalid observation reference")
        for item in self._items:
            if item.observation_id != evidence.observation_id:
                continue
            if item != evidence:
                raise ValueError("Conflicting observation reference")
            return
        self._items.append(evidence)

    def context_for(
        self, at_ms: int, target: Target, *, exclude_id: str | None = None,
    ) -> tuple[CombatEvidence, ...]:
        """Return only preceding, explicitly same-target observations."""
        return tuple(sorted(
            (item for item in self._items
             if item.target == target and item.observation_id != exclude_id
             and 0 <= at_ms - item.at_ms <= self.window_ms),
            key=lambda item: (item.at_ms, item.observation_id),
        ))

    def reset(self) -> None:
        self._items.clear()


def describe_health_change(previous: int | None, current: int | None) -> dict[str, int | str | None] | None:
    """Describe a confirmed absolute HP transition, without claiming damage/healing.

    Use only after temporal confirmation. Zero to positive is an observed
    recovery, whose mechanism remains unknown. A missing value is not zero.
    """
    if (type(previous) is not int or type(current) is not int
            or previous < 0 or current < 0 or previous == current):
        return None
    change = current - previous
    classification = ("observed_recovery" if previous == 0 and current > 0 else
                      "observed_hp_increase" if change > 0 else "observed_hp_decrease")
    return {"classification": classification, "previous_hp": previous,
            "observed_hp": current, "net_change": change, "cause": None}


def describe_counter_change(previous: int | None, current: int | None) -> dict[str, int | str] | None:
    """Describe confirmed shield/charge counts. Unknown is not removal."""
    if (type(previous) is not int or type(current) is not int
            or previous < 0 or current < 0 or previous == current):
        return None
    return {"classification": "observed_counter_change", "previous": previous,
            "current": current, "net_change": current - previous}
