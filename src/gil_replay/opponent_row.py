"""Unbound visible PvE rows: preserve screen order, never invent identities."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import cv2
import numpy as np

OPPONENT_ROW_REGION = (225/772, 30/360, 550/772, 165/360)


@dataclass(frozen=True)
class OpponentRow:
    hp: tuple[int | None, ...]
    target: int | None
    portraits: tuple[bytes | None, ...] = field(default=(), compare=False, repr=False)

    @classmethod
    def from_observation(
        cls, observation: dict[str, Any], *, allow_three: bool = False,
    ) -> OpponentRow | None:
        count = observation.get("count")
        hp = observation.get("foe")
        target = observation.get("enemy_target")
        # A shortened living row with explicit knockout slots belongs to
        # the stable three-slot adapter, not the unbound PvE row.
        if (
            type(count) is not int or count not in ((1, 2, 3, 4) if allow_three else (1, 2, 4))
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

    def with_portraits(self, frame: np.ndarray) -> OpponentRow:
        """Sample aligned card art, excluding HP badges and most HUD edges."""
        centers = {
            1: (386,), 2: (348, 426), 3: (307, 386, 464),
            4: (269, 348, 428, 507),
        }.get(len(self.hp))
        if (
            frame.shape != (360, 772, 3) or frame.dtype != np.uint8
            or centers is None or self.target is None
        ):
            return self
        portraits: list[bytes | None] = []
        for slot, x in enumerate(centers):
            top = 74 if slot == self.target else 58
            crop = frame[top:top+60, x-20:x+20]
            if float(crop.astype(np.float32).std(axis=(0, 1)).mean()) < 18:
                portraits.append(None)
            else:
                portraits.append(cv2.resize(crop, (12, 16), interpolation=cv2.INTER_AREA).tobytes())
        return replace(self, portraits=tuple(portraits))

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
        self.last_bindings: tuple[str | None, ...] = ()

    def push(
        self, at_ms: int, row: OpponentRow | None, bindings: tuple[str | None, ...] = (),
    ) -> OpponentRow | None:
        if self.previous_at_ms is not None and at_ms <= self.previous_at_ms:
            return None
        adjacent = (self.previous_at_ms is not None
                    and at_ms - self.previous_at_ms <= self.max_gap_ms)
        confirmed = row is not None and adjacent and row == self.previous
        self.previous = row
        self.previous_at_ms = at_ms
        if not confirmed or (row == self.last_emitted and bindings == self.last_bindings):
            return None
        self.last_emitted = row
        self.last_bindings = bindings
        return row


class PortraitTrackBinder:
    """Associate mutually unique portraits; never claim catalog identity."""

    def __init__(self, max_gap_ms: int, *, max_distance: float = 12, margin: float = 6):
        self.max_gap_ms = max_gap_ms
        self.max_distance = max_distance
        self.margin = margin
        self.next_id = 1
        self.reset()

    def reset(self) -> None:
        # IDs are monotonic within the recorder, even across battles.
        self.previous_at_ms: int | None = None
        self.previous: tuple[bytes, ...] = ()
        self.previous_ids: tuple[str | None, ...] = ()

    @staticmethod
    def _distance(a: bytes, b: bytes) -> float:
        first = np.frombuffer(a, dtype=np.uint8).astype(np.int16)
        second = np.frombuffer(b, dtype=np.uint8).astype(np.int16)
        return float(np.abs(first-second).mean())

    def _unique_best(self, distances: list[float]) -> int | None:
        ranked = sorted(range(len(distances)), key=distances.__getitem__)
        if not ranked or distances[ranked[0]] > self.max_distance:
            return None
        if len(ranked) > 1 and distances[ranked[1]] - distances[ranked[0]] < self.margin:
            return None
        return ranked[0]

    def push(self, at_ms: int, row: OpponentRow | None) -> tuple[str | None, ...]:
        if self.previous_at_ms is not None and at_ms <= self.previous_at_ms:
            return ()
        if (
            row is None or len(row.portraits) != len(row.hp)
            or any(p is None or len(p) != 12*16*3 for p in row.portraits)
        ):
            self.reset()
            self.previous_at_ms = at_ms
            return ()
        current = tuple(p for p in row.portraits if p is not None)
        bindings: list[str | None] = [None] * len(current)
        if (
            self.previous_at_ms is not None
            and at_ms - self.previous_at_ms <= self.max_gap_ms
            and self.previous
        ):
            distances = [[self._distance(a, b) for b in current] for a in self.previous]
            forward = [self._unique_best(line) for line in distances]
            backward = [
                self._unique_best([line[j] for line in distances]) for j in range(len(current))
            ]
            for i, j in enumerate(forward):
                if j is None or backward[j] != i:
                    continue
                if any(self._distance(self.previous[i], p) < self.margin
                       for k, p in enumerate(self.previous) if k != i):
                    continue
                if any(self._distance(current[j], p) < self.margin
                       for k, p in enumerate(current) if k != j):
                    continue
                identity = self.previous_ids[i]
                if identity is None:
                    identity = f"pve-track-{self.next_id:04d}"
                    self.next_id += 1
                bindings[j] = identity
        self.previous = current
        self.previous_ids = tuple(bindings)
        self.previous_at_ms = at_ms
        return self.previous_ids
