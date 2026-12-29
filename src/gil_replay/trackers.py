"""Match-local observation stability trackers.

Trackers own only temporal candidate state. The recorder decides what evidence
and events to persist; thresholds and event ordering remain unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BattleCounterTracker:
    candidate: tuple[int, int] | None = None
    count: int = 0

    def push(self, candidate: tuple[int, int]) -> bool:
        if candidate == self.candidate:
            self.count += 1
        else:
            self.candidate = candidate
            self.count = 1
        return self.count >= 2


@dataclass
class FieldDiceTracker:
    max_gap_ms: int
    candidate: tuple[str, ...] | None = None
    count: int = 0
    candidate_at_ms: int | None = None
    last_emitted: tuple[str, ...] | None = None
    last_observation_ms: int = -1000

    def push(self, at_ms: int, faces: tuple[str, ...]) -> bool:
        contiguous = (
            self.candidate_at_ms is not None
            and at_ms - self.candidate_at_ms <= self.max_gap_ms
        )
        if faces == self.candidate and contiguous:
            self.count += 1
        else:
            self.candidate = faces
            self.count = 1
        self.candidate_at_ms = at_ms
        required_samples = 8 if not faces else 4
        if self.count < required_samples or at_ms - self.last_observation_ms < 1000:
            return False
        self.last_observation_ms = at_ms
        return True

    def changed(self, faces: tuple[str, ...]) -> bool:
        return self.last_emitted is None or sorted(faces) != sorted(self.last_emitted)


@dataclass
class HandSampleTracker:
    candidate: int | None = None
    count: int = 0
    at_ms: int | None = None
    geometry: tuple[float, ...] | None = None
    observations: list[list[dict[str, Any]]] = field(default_factory=list)

    @staticmethod
    def _hand_geometry(
        count_observation: dict[str, Any] | None,
    ) -> tuple[float, ...] | None:
        if not count_observation:
            return None
        positions = count_observation.get("edge_positions")
        if not isinstance(positions, list):
            return None
        try:
            return tuple(float(value) for value in positions)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _compatible_hand_geometry(
        previous: tuple[float, ...] | None,
        current: tuple[float, ...] | None,
    ) -> bool:
        if previous is None or current is None:
            return True
        return len(previous) == len(current) and all(
            abs(left - right) <= 0.03 for left, right in zip(previous, current, strict=True)
        )

    def push(
        self, at_ms: int, cards: list[dict[str, Any]],
        count_observation: dict[str, Any] | None,
    ) -> bool:
        observed_count = len(cards)
        geometry = self._hand_geometry(count_observation)
        gap_is_compatible = self.at_ms is None or at_ms - self.at_ms <= 3500
        if (
            observed_count == self.candidate
            and gap_is_compatible
            and self._compatible_hand_geometry(self.geometry, geometry)
        ):
            self.count += 1
            self.observations.append(cards)
            del self.observations[:-4]
        else:
            self.candidate = observed_count
            self.count = 1
            self.observations = [cards]
        self.at_ms = at_ms
        self.geometry = geometry
        return self.count >= 2


def dice_delta(
    previous: tuple[str, ...] | None, current: tuple[str, ...]
) -> dict[str, dict[str, int]]:
    def count(values: tuple[str, ...]) -> dict[str, int]:
        result: dict[str, int] = {}
        for value in values:
            result[value] = result.get(value, 0) + 1
        return result

    before = count(previous or ())
    after = count(current)
    keys = sorted(before.keys() | after.keys())
    return {
        "added": {
            key: after[key] - before.get(key, 0)
            for key in keys
            if after.get(key, 0) > before.get(key, 0)
        },
        "removed": {
            key: before[key] - after.get(key, 0)
            for key in keys
            if before.get(key, 0) > after.get(key, 0)
        },
    }
