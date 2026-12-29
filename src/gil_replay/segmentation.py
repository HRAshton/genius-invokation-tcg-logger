"""Temporal grouping of frame-level observations into evidence-bearing episodes."""
from __future__ import annotations

from typing import Any

import numpy as np

from .analysis import FrameAnalysis
from .vision import aggregate_detections


class PhaseSegmenter:
    def __init__(self, max_gap_ms: int = 750):
        self.max_gap_ms = max_gap_ms
        self._items: list[dict[str, Any]] = []

    @staticmethod
    def _proof_rank(item: dict[str, Any]) -> tuple[float, ...]:
        details = item.get("details", {})
        if item["label"] == "starting_hand":
            return (float(len(details.get("selected_positions", []))), float(item["score"]))
        if item["label"] == "reroll":
            return (
                float(len(details.get("selected_positions", []))),
                float(sum(details.get("bright_fractions", []))),
                float(item["score"]),
            )
        return (float(item["score"]),)

    def _retain_proof_candidate(self, item: dict[str, Any], frame: np.ndarray) -> None:
        current = next((value for value in self._items if "_proof_frame" in value), None)
        if current is not None and self._proof_rank(current) >= self._proof_rank(item):
            return
        for value in self._items:
            value.pop("_proof_frame", None)
        item["_proof_frame"] = frame.copy()

    def push(
        self, analysis: FrameAnalysis, proof_frame: np.ndarray | None = None
    ) -> list[dict[str, Any]]:
        completed: list[dict[str, Any]] = []
        if analysis.phase is not None:
            item: dict[str, Any] = {
                "label": analysis.phase,
                "score": analysis.phase_score,
                "at_ms": analysis.at_ms,
                "details": analysis.details,
            }
            if self._items and (
                item["label"] != self._items[-1]["label"]
                or item["at_ms"] - self._items[-1]["at_ms"] > self.max_gap_ms
            ):
                completed.extend(aggregate_detections(self._items, self.max_gap_ms))
                self._items = []
            if proof_frame is not None:
                if item["label"] == "starting_hand" and item.get("details", {}).get("hand_cards"):
                    if not any("_initial_hand_proof_frame" in value for value in self._items):
                        item["_initial_hand_proof_frame"] = proof_frame.copy()
                    for previous in self._items:
                        previous.pop("_final_hand_proof_frame", None)
                    item["_final_hand_proof_frame"] = proof_frame.copy()
                self._retain_proof_candidate(item, proof_frame)
            self._items.append(item)
        elif self._items and analysis.at_ms - self._items[-1]["at_ms"] > self.max_gap_ms:
            completed.extend(aggregate_detections(self._items, self.max_gap_ms))
            self._items = []
        return completed

    def flush(self) -> list[dict[str, Any]]:
        completed = aggregate_detections(self._items, self.max_gap_ms)
        self._items = []
        return completed


class CardPresentationSegmenter:
    """Collapse a flash/artwork animation into one evidence-bearing action."""

    def __init__(self, max_gap_ms: int = 750):
        self.max_gap_ms = max_gap_ms
        self._items: list[dict[str, Any]] = []

    @staticmethod
    def _rank(item: dict[str, Any]) -> tuple[int, float]:
        return (int(item.get("stage") == "artwork"), float(item.get("score", 0.0)))

    def _finish(self) -> list[dict[str, Any]]:
        if not self._items:
            return []
        artwork = [item for item in self._items if item.get("stage") == "artwork"]
        if not artwork:
            self._items = []
            return []
        best = max(artwork, key=self._rank)
        result = {key: value for key, value in best.items() if key != "_proof_frame"}
        result.update(
            {
                "start_ms": int(self._items[0]["at_ms"]),
                "end_ms": int(self._items[-1]["at_ms"]),
                "samples": len(self._items),
            }
        )
        if "_proof_frame" in best:
            result["_proof_frame"] = best["_proof_frame"]
        self._items = []
        return [result]

    def push(
        self,
        analysis: FrameAnalysis,
        proof_frame: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        presentation = analysis.card_presentation
        if presentation is None:
            if self._items and analysis.at_ms - int(self._items[-1]["at_ms"]) > self.max_gap_ms:
                return self._finish()
            return []
        item: dict[str, Any] = {**presentation, "at_ms": analysis.at_ms}
        completed: list[dict[str, Any]] = []
        if self._items:
            last = self._items[-1]
            actor = item.get("actor_side")
            prior_actor = last.get("actor_side")
            actor_changed = actor in {"player", "opponent"} and (
                prior_actor in {"player", "opponent"} and actor != prior_actor
            )
            previous = next((value for value in reversed(self._items)
                             if value.get("stage") == "artwork" and value.get("match")), None)
            current_match = item.get("match") or {}
            identity_changed = (
                item.get("stage") == "artwork" and previous is not None
                and current_match.get("entity_id") is not None
                and previous["match"].get("entity_id") is not None
                and current_match["entity_id"] != previous["match"]["entity_id"]
            )
            if (analysis.at_ms - int(last["at_ms"]) > self.max_gap_ms
                    or actor_changed or identity_changed):
                completed = self._finish()
        if presentation.get("stage") == "artwork":
            previous = max(
                (value for value in self._items if value.get("stage") == "artwork"),
                key=self._rank,
                default=None,
            )
            if previous is None or self._rank(item) > self._rank(previous):
                if previous is not None:
                    previous.pop("_proof_frame", None)
                if proof_frame is not None:
                    item["_proof_frame"] = proof_frame.copy()
        self._items.append(item)
        return completed

    def flush(self) -> list[dict[str, Any]]:
        return self._finish()


class ElementalTuningSegmenter:
    """Collapse consecutive tuning frames into one semantic card removal."""

    def __init__(self, max_gap_ms: int = 1500):
        self.max_gap_ms = max_gap_ms
        self._items: list[dict[str, Any]] = []

    @staticmethod
    def _rank(item: dict[str, Any]) -> tuple[int, float, float]:
        match = item.get("match")
        return (
            int(match is not None),
            float((match or {}).get("confidence", 0.0)),
            float(item.get("score", 0.0)),
        )

    def _finish(self) -> list[dict[str, Any]]:
        if not self._items:
            return []
        best = max(self._items, key=self._rank)
        result = {key: value for key, value in best.items() if key != "_proof_frame"}
        result.update(
            {
                "start_ms": int(self._items[0]["at_ms"]),
                "end_ms": int(self._items[-1]["at_ms"]),
                "samples": len(self._items),
            }
        )
        if "_proof_frame" in best:
            result["_proof_frame"] = best["_proof_frame"]
        self._items = []
        return [result]

    def push(
        self,
        analysis: FrameAnalysis,
        proof_frame: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        tuning = analysis.elemental_tuning
        if tuning is None:
            if self._items and analysis.at_ms - int(self._items[-1]["at_ms"]) > self.max_gap_ms:
                return self._finish()
            return []
        item: dict[str, Any] = {**tuning, "at_ms": analysis.at_ms}
        completed: list[dict[str, Any]] = []
        if self._items and analysis.at_ms - int(self._items[-1]["at_ms"]) > self.max_gap_ms:
            completed = self._finish()
        previous = max(self._items, key=self._rank, default=None)
        if previous is None or self._rank(item) > self._rank(previous):
            if previous is not None:
                previous.pop("_proof_frame", None)
            if proof_frame is not None:
                item["_proof_frame"] = proof_frame.copy()
        self._items.append(item)
        return completed

    def flush(self) -> list[dict[str, Any]]:
        return self._finish()
