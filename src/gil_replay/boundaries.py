"""Temporal match-boundary detection, independent of image recognition."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BoundaryConfig:
    enter_score: float = 0.65
    exit_score: float = 0.38
    enter_ms: int = 1000
    exit_ms: int = 4000


@dataclass(frozen=True)
class BoundaryEvent:
    kind: str
    at_ms: int
    reason: str
    observed_since_ms: int


class MatchBoundaryDetector:
    """Debounced OUTSIDE/MATCH machine for uninterrupted TCG matches."""

    def __init__(self, config: BoundaryConfig | None = None):
        self.config = config or BoundaryConfig()
        self.state = "outside"
        self._present_since: int | None = None
        self._absent_since: int | None = None

    def update(
        self, at_ms: int, score: float, *, explicit_end: bool = False
    ) -> list[BoundaryEvent]:
        events: list[BoundaryEvent] = []
        if self.state == "outside":
            if score >= self.config.enter_score:
                self._present_since = at_ms if self._present_since is None else self._present_since
                if at_ms - self._present_since >= self.config.enter_ms:
                    events.append(
                        BoundaryEvent(
                            "match_started", at_ms, "tcg_field_stable", self._present_since
                        )
                    )
                    self.state = "match"
                    self._present_since = None
                    self._absent_since = None
            else:
                self._present_since = None
            return events

        if explicit_end:
            events.append(BoundaryEvent("match_ended", at_ms, "result_screen", at_ms))
            self.state = "outside"
            self._present_since = None
            self._absent_since = None
            return events

        if score <= self.config.exit_score:
            self._absent_since = at_ms if self._absent_since is None else self._absent_since
            if at_ms - self._absent_since >= self.config.exit_ms:
                events.append(
                    BoundaryEvent("match_ended", at_ms, "tcg_field_absent", self._absent_since)
                )
                self.state = "outside"
                self._present_since = None
                self._absent_since = None
        else:
            self._absent_since = None
        return events

    def finish(self, at_ms: int) -> list[BoundaryEvent]:
        if self.state != "match":
            return []
        self.state = "outside"
        self._present_since = None
        self._absent_since = None
        return [BoundaryEvent("match_ended", at_ms, "source_ended", at_ms)]
