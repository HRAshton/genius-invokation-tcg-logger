"""Optional calibrated combat indicators and conservative temporal deduplication.

Indicator recognition establishes only what was visible. Source and target
bindings require independently matched anchors that establish both slot identity
and the indicator's explicit association with that slot. A nearby portrait
alone is insufficient. The host must confirm field layout and slot identity
before mapping these bindings to Replay characters.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from .character_tracking import Side

Box = tuple[int, int, int, int]
CueKind = Literal["damage_number", "healing_number", "reaction", "skill"]
SlotBinding = tuple[Side, int]


@dataclass(frozen=True)
class CueAnchor:
    box: Box
    image: np.ndarray


@dataclass(frozen=True)
class CueBinding:
    slot: SlotBinding
    anchors: tuple[CueAnchor, ...]


@dataclass(frozen=True)
class CombatCueSpec:
    id: str
    kind: CueKind
    value: int | str
    visual: CueAnchor
    target: CueBinding | None = None
    source: CueBinding | None = None


@dataclass(frozen=True)
class CombatCueObservation:
    id: str
    kind: CueKind
    value: int | str
    box: Box
    confidence: float
    target: SlotBinding | None = None
    source: SlotBinding | None = None


@dataclass(frozen=True)
class CombatCueEpisode:
    since_ms: int
    at_ms: int
    observation: CombatCueObservation


def _score(frame: np.ndarray, anchor: CueAnchor) -> tuple[float, bool]:
    x, y, w, h = anchor.box
    image = anchor.image
    if (x < 0 or y < 0 or w < 2 or h < 2 or x+w > 772 or y+h > 360
            or image.shape != (h, w, 3) or image.dtype != np.uint8
            or not np.ptp(image, axis=(0, 1)).any()):
        return -1.0, False
    sample = frame[y:y+h, x:x+w]
    score = float(cv2.matchTemplate(sample, image, cv2.TM_CCOEFF_NORMED)[0, 0])
    difference = float(np.abs(sample.astype(np.int16) - image.astype(np.int16)).mean())
    return score, score >= .95 and difference <= 15


def boxes_overlap(a: Box, b: Box) -> bool:
    x, y, w, h = a
    xx, yy, ww, hh = b
    return x < xx+ww and xx < x+w and y < yy+hh and yy < y+h


def _binding(frame: np.ndarray, binding: CueBinding | None, visual: Box) -> SlotBinding | None:
    if (binding is None or len(binding.anchors) < 2 or binding.slot[0] not in ("player", "opponent")
            or type(binding.slot[1]) is not int or not 0 <= binding.slot[1] < 3):
        return None
    boxes = [visual]
    for anchor in binding.anchors:
        if any(boxes_overlap(anchor.box, box) for box in boxes):
            return None
        boxes.append(anchor.box)
    return binding.slot if all(_score(frame, a)[1] for a in binding.anchors) else None


def observe_combat_cues(
    frame: np.ndarray, specs: tuple[CombatCueSpec, ...],
) -> tuple[CombatCueObservation, ...]:
    """Observe verified indicators, abstaining on ambiguous templates."""
    if not isinstance(frame, np.ndarray) or frame.shape != (360, 772, 3) or frame.dtype != np.uint8:
        return ()
    groups: dict[Box, list[tuple[float, bool, CombatCueSpec]]] = {}
    for spec in specs:
        score, matched = _score(frame, spec.visual)
        groups.setdefault(spec.visual.box, []).append((score, matched, spec))
    result = []
    for candidates in groups.values():
        candidates.sort(key=lambda item: item[0], reverse=True)
        score, matched, spec = candidates[0]
        if not matched or len(candidates) > 1 and score - candidates[1][0] < .06:
            continue
        result.append(CombatCueObservation(
            spec.id, spec.kind, spec.value, spec.visual.box, round(score, 3),
            _binding(frame, spec.target, spec.visual.box), _binding(frame, spec.source, spec.visual.box),
        ))
    return tuple(sorted(result, key=lambda cue: cue.id))


@dataclass
class _Candidate:
    since_ms: int
    last_ms: int
    previous: CombatCueObservation
    emitted: bool = False


class CombatCueEpisodes:
    """Emit after adjacent agreement; suppress repeated visible indicators."""

    def __init__(self, max_gap_ms: int = 750, release_ms: int = 750) -> None:
        if max_gap_ms < 1 or release_ms < 1:
            raise ValueError("Invalid cue timing")
        self.max_gap_ms = max_gap_ms
        self.release_ms = release_ms
        self._last_ms: int | None = None
        self._states: dict[str, _Candidate] = {}

    def push(
        self, at_ms: int, observations: tuple[CombatCueObservation, ...],
    ) -> tuple[CombatCueEpisode, ...]:
        if at_ms < 0 or self._last_ms is not None and at_ms <= self._last_ms:
            raise ValueError("Cue timestamps must increase")
        if len({cue.id for cue in observations}) != len(observations):
            raise ValueError("Duplicate cue IDs")
        previous_ms = self._last_ms
        self._last_ms = at_ms
        for key in list(self._states):
            if at_ms - self._states[key].last_ms >= self.release_ms:
                del self._states[key]
        episodes = []
        for cue in observations:
            state = self._states.get(cue.id)
            if state is None:
                self._states[cue.id] = _Candidate(at_ms, at_ms, cue)
                continue
            contiguous = state.last_ms == previous_ms and at_ms - state.last_ms <= self.max_gap_ms
            if not state.emitted and contiguous:
                prior = state.previous
                if (prior.kind, prior.value, prior.box) != (cue.kind, cue.value, cue.box):
                    raise ValueError("Conflicting cue ID")
                stable = CombatCueObservation(
                    cue.id, cue.kind, cue.value, cue.box, min(prior.confidence, cue.confidence),
                    cue.target if cue.target == prior.target else None,
                    cue.source if cue.source == prior.source else None,
                )
                episodes.append(CombatCueEpisode(state.since_ms, at_ms, stable))
                state.emitted = True
            elif not contiguous and not state.emitted:
                state.since_ms = at_ms
            state.last_ms = at_ms
            state.previous = cue
        return tuple(episodes)
