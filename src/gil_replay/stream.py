from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import numpy as np
from scipy.optimize import linear_sum_assignment

from .action_banners import BannerEpisodes, observe_action_banner
from .atomic_files import atomic_write_bytes
from .battle import BattleCounterDetector
from .catalog import CardCatalog
from .ledger import LedgerWriter, verify_bundle
from .media import save_array_frame
from .presence import (
    active_content_bounds,
    detect_tcg_presence,
    normalize_viewport,
    presence_as_dict,
    uses_tall_layout,
)
from .proof import build_live_proof_package, file_sha256
from .recognition import (
    detect_action_hand_count,
    detect_card_presentation,
    detect_elemental_tuning,
    detect_starting_hand_layout,
    observe_action_hand,
    observe_character_roster,
    observe_starting_hand,
)
from .vision import (
    PhaseTemplateDetector,
    aggregate_detections,
    detect_card_candidates,
    detect_dice,
    detect_field_dice,
    detect_language_neutral_phase,
    detect_mulligan,
    detect_reward_victory,
    unzoom_to_reference,
)
from .visual_identity import CatalogVisualMatcher, hamming_distance

_HAND_STATE_CONTINUITY_WINDOW_MS = 20_000


def _peak_rss_bytes() -> int | None:
    """Return process peak resident memory using the native platform counter."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        get_current_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_current_process.argtypes = []
        get_current_process.restype = wintypes.HANDLE
        get_process_memory_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        get_process_memory_info.restype = wintypes.BOOL
        if not get_process_memory_info(
            get_current_process(),
            ctypes.byref(counters),
            counters.cb,
        ):
            return None
        return int(counters.PeakWorkingSetSize)
    try:
        import resource
    except ImportError:
        return None
    peak = int(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # type: ignore[attr-defined]
    )
    return peak if sys.platform == "darwin" else peak * 1024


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


@dataclass(frozen=True)
class FrameAnalysis:
    at_ms: int
    presence: dict[str, Any]
    phase: str | None
    phase_score: float
    details: dict[str, Any]
    battle_counter: dict[str, Any] | None = None
    field_dice: dict[str, Any] | None = None
    card_presentation: dict[str, Any] | None = None
    character_roster: list[dict[str, Any]] | None = None
    action_hand: list[dict[str, Any]] | None = None
    action_hand_count: dict[str, Any] | None = None
    elemental_tuning: dict[str, Any] | None = None
    action_banner: dict[str, Any] | None = None


class StreamFrameAnalyzer:
    def __init__(self, catalog: CardCatalog | None = None):
        self.phase_detector = PhaseTemplateDetector()
        self.battle_detector = BattleCounterDetector()
        self.visual_matcher = CatalogVisualMatcher(catalog) if catalog is not None else None
        self.crop_zoom: tuple[float, float] | None = None
        self.next_battle_check_ms = 0
        self.next_roster_check_ms = 0
        self.next_hand_check_ms = 0
        self.expected_hand_count = 5
        self._starting_hand_grace_until_ms = 0
        self._post_mulligan_candidate: tuple[str, ...] | None = None
        self._post_mulligan_candidate_count = 0
        self._tall_roster_ready = False

    def reset_geometry(self) -> None:
        self.crop_zoom = None
        self.next_battle_check_ms = 0
        self.next_roster_check_ms = 0
        self.next_hand_check_ms = 0
        self.expected_hand_count = 5
        self._starting_hand_grace_until_ms = 0
        self._post_mulligan_candidate = None
        self._post_mulligan_candidate_count = 0
        self._tall_roster_ready = False

    def analyze(self, at_ms: int, frame: np.ndarray) -> FrameAnalysis:
        presence = detect_tcg_presence(frame)
        content_bounds = active_content_bounds(frame)
        tall_layout = uses_tall_layout(frame, content_bounds=content_bounds)
        # Result screens can cover the teal field completely, so phase
        # recognition must still run while presence is near zero.
        normalized = normalize_viewport(
            frame,
            presence.viewport,
            content_bounds=content_bounds,
        )
        canonical = (
            unzoom_to_reference(normalized, self.crop_zoom) if self.crop_zoom else normalized
        )
        phase, phase_score, _ = self.phase_detector.detect(canonical)
        reward_victory_score = detect_reward_victory(canonical)
        if reward_victory_score >= 0.70 and reward_victory_score > phase_score:
            phase, phase_score = "victory", reward_victory_score
        if phase is None and presence.score >= 0.65 and tall_layout:
            phase, phase_score = detect_language_neutral_phase(canonical)
        if phase is None and presence.score >= 0.65:
            recovered_phase, recovered_score, zoom = self.phase_detector.detect_centered_crop(
                normalized
            )
            if recovered_phase is not None and zoom is not None:
                phase, phase_score = recovered_phase, recovered_score
                self.crop_zoom = zoom
                canonical = unzoom_to_reference(normalized, zoom)
        elif phase is not None and self.crop_zoom is None:
            self.crop_zoom = (1.0, 1.0)
        if tall_layout and phase in {"action_phase", "localized_phase_banner"}:
            self._tall_roster_ready = True
        details: dict[str, Any] = {}
        if phase == "starting_hand":
            self._starting_hand_grace_until_ms = max(
                self._starting_hand_grace_until_ms,
                at_ms + 7000,
            )
            details = detect_mulligan(canonical)
            details["hand_cards"] = observe_starting_hand(canonical, self.visual_matcher)
        elif (
            phase is None
            and self.visual_matcher is not None
            and at_ms <= self._starting_hand_grace_until_ms
            and presence.score >= 0.65
        ):
            post_layout = detect_starting_hand_layout(normalized)
            post_cards = observe_starting_hand(normalized, self.visual_matcher)
            top_candidates = [
                list(card.get("candidates", []))[0] for card in post_cards if card.get("candidates")
            ]
            fingerprint = tuple(str(candidate["entity_id"]) for candidate in top_candidates)
            if fingerprint == self._post_mulligan_candidate:
                self._post_mulligan_candidate_count += 1
            else:
                self._post_mulligan_candidate = fingerprint
                self._post_mulligan_candidate_count = 1
            if (
                post_layout is not None
                and len(fingerprint) == 5
                and self._post_mulligan_candidate_count >= 2
                and min(float(candidate.get("confidence", 0.0)) for candidate in top_candidates)
                >= 0.77
            ):
                phase = "starting_hand"
                phase_score = 0.70
                canonical = normalized
                details = detect_mulligan(canonical)
                details["hand_cards"] = post_cards
                details["hand_stage"] = "post_mulligan"
                details["post_mulligan_layout"] = post_layout
        elif phase in {"reroll", "roll_result"}:
            details = detect_dice(canonical, include_selection=phase == "reroll")
        elif phase == "action_phase":
            details = detect_card_candidates(canonical)
        field_dice: dict[str, Any] | None = None
        if presence.score >= 0.65 and phase not in {
            "starting_hand",
            "reroll",
            "roll_result",
            "victory",
        }:
            field_dice = detect_field_dice(canonical)
            if not field_dice["valid_layout"]:
                field_dice = None
        battle_counter: dict[str, Any] | None = None
        if at_ms >= self.next_battle_check_ms and presence.score >= 0.40:
            self.next_battle_check_ms = at_ms + 2000
            detected_counter = self.battle_detector.detect(canonical)
            if detected_counter is not None:
                battle_counter = {
                    "index": detected_counter.index,
                    "total": detected_counter.total,
                    "confidence": detected_counter.confidence,
                    "text": detected_counter.text,
                    "method": detected_counter.method,
                }
        card_presentation: dict[str, Any] | None = None
        character_roster: list[dict[str, Any]] | None = None
        action_hand: list[dict[str, Any]] | None = None
        action_hand_count: dict[str, Any] | None = None
        elemental_tuning: dict[str, Any] | None = None
        field_view = presence.score >= 0.65 and phase not in {
            "starting_hand",
            "reroll",
            "roll_result",
            "victory",
        }
        if field_view:
            card_presentation = detect_card_presentation(
                canonical,
                self.visual_matcher,
                tall_layout=tall_layout,
            )
            if card_presentation is None:
                elemental_tuning = detect_elemental_tuning(canonical, self.visual_matcher)
            visual_action = card_presentation is not None or elemental_tuning is not None
            if (
                at_ms >= self.next_roster_check_ms
                and not visual_action
                and (not tall_layout or self._tall_roster_ready)
            ):
                # Reference recordings retry quickly so the recorder's 10s
                # cadence receives the first stable post-animation frame.
                # Tall layouts use the cheaper cadence validated by their
                # delayed action-banner start.
                self.next_roster_check_ms = at_ms + (10_000 if tall_layout else 2000)
                character_roster = observe_character_roster(
                    canonical,
                    self.visual_matcher,
                    tall_layout=tall_layout,
                )
            if at_ms >= self.next_hand_check_ms and not visual_action and not tall_layout:
                # Sample action hand more frequently (1s) to reduce missed checks
                # when brief card animations or phase jitter skip the 2s cadence.
                self.next_hand_check_ms = at_ms + 1000
                action_hand_count = detect_action_hand_count(canonical)
                if action_hand_count is not None:
                    action_hand = observe_action_hand(
                        canonical,
                        self.visual_matcher,
                        hand_count=int(action_hand_count["count"]),
                    )
        return FrameAnalysis(
            at_ms=at_ms,
            presence=presence_as_dict(presence),
            phase=phase,
            phase_score=round(phase_score, 6),
            details=details,
            battle_counter=battle_counter,
            field_dice=field_dice,
            card_presentation=card_presentation,
            character_roster=character_roster,
            action_hand=action_hand,
            action_hand_count=action_hand_count,
            elemental_tuning=elemental_tuning,
            action_banner=observe_action_banner(canonical) if field_view else None,
        )


def _windows_desktop_capture_source(source: str) -> str | None:
    """Normalize a Windows desktop capture target into ffmpeg's gdigrab input."""
    if os.name != "nt":
        return None
    token = source.strip().lower()
    if token in {"desktop", "screen"}:
        return "desktop"
    if token.startswith(("desktop:", "screen:")):
        suffix = token.split(":", 1)[1]
        if not suffix or suffix.isdigit():
            return "desktop"
    return None


def iter_stream_frames(
    source: str,
    *,
    fps: float = 4.0,
    width: int = 960,
    height: int = 540,
    realtime: bool = False,
) -> Iterator[tuple[int, np.ndarray]]:
    """Decode a local file, direct media URL, or ffmpeg-supported stream."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and greater than zero")
    if width <= 0 or height <= 0:
        raise ValueError("frame dimensions must be positive")
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"]
    if realtime:
        command.append("-re")

    desktop_source = _windows_desktop_capture_source(source)
    if desktop_source is not None:
        command.extend(["-f", "gdigrab", "-framerate", str(fps), "-i", desktop_source])
    else:
        command.extend(["-i", source])

    command.extend(
        [
            "-an",
            "-sn",
            "-dn",
            "-vf",
            (
                f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
            ),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    assert process.stdout is not None
    frame_size = width * height * 3
    index = 0
    try:
        while True:
            data = process.stdout.read(frame_size)
            if not data:
                break
            if len(data) != frame_size:
                raise RuntimeError("Incomplete frame received from ffmpeg")
            frame = np.frombuffer(data, dtype=np.uint8).reshape((height, width, 3)).copy()
            yield round(index * 1000 / fps), frame
            index += 1
    except BaseException as error:
        process.stdout.close()
        try:
            _stop_ffmpeg(process)
        except (OSError, subprocess.TimeoutExpired) as cleanup_error:
            error.add_note(f"ffmpeg cleanup failed: {cleanup_error}")
        raise
    else:
        process.stdout.close()
        try:
            return_code = process.wait(timeout=5)
        except subprocess.TimeoutExpired as error:
            try:
                _stop_ffmpeg(process)
            except (OSError, subprocess.TimeoutExpired) as cleanup_error:
                error.add_note(f"ffmpeg cleanup failed: {cleanup_error}")
            raise RuntimeError("ffmpeg did not exit after end of stream") from error
        if return_code != 0:
            raise RuntimeError(f"ffmpeg stream failed with status {return_code}")


def _stop_ffmpeg(process: subprocess.Popen) -> None:
    """Terminate an abandoned decoder, escalating if it does not exit."""
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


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
        item = {**presentation, "at_ms": analysis.at_ms}
        if proof_frame is not None and presentation.get("stage") == "artwork":
            item["_proof_frame"] = proof_frame.copy()
        if self._items and analysis.at_ms - int(self._items[-1]["at_ms"]) > self.max_gap_ms:
            completed = self._finish()
            self._items.append(item)
            return completed
        self._items.append(item)
        return []

    def flush(self) -> list[dict[str, Any]]:
        return self._finish()


class ElementalTuningSegmenter:
    """Collapse consecutive tuning frames into one semantic card removal."""

    def __init__(self, max_gap_ms: int = 1500):
        self.max_gap_ms = max_gap_ms
        self._items: list[dict[str, Any]] = []

    def _finish(self) -> list[dict[str, Any]]:
        if not self._items:
            return []
        best = max(
            self._items,
            key=lambda item: (
                int(item.get("match") is not None),
                float(item.get("match", {}).get("confidence", 0.0)),
                float(item.get("score", 0.0)),
            ),
        )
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
        item = {**tuning, "at_ms": analysis.at_ms}
        if proof_frame is not None:
            item["_proof_frame"] = proof_frame.copy()
        if self._items and analysis.at_ms - int(self._items[-1]["at_ms"]) > self.max_gap_ms:
            completed = self._finish()
            self._items.append(item)
            return completed
        self._items.append(item)
        return []

    def flush(self) -> list[dict[str, Any]]:
        return self._finish()


def _players(observer_id: str, opponent_id: str) -> list[dict[str, Any]]:
    return [
        {
            "id": player_id,
            "hand_count": 5,
            "deck_count": 25,
            "characters": [
                {"id": f"{player_id}.character_{index}", "max_hp": 10} for index in range(1, 4)
            ],
            "active_character": f"{player_id}.character_1",
        }
        for player_id in (observer_id, opponent_id)
    ]


def _safe_source_label(source: str) -> str:
    # A media URL can contain credentials in its path as well as its query.
    # Persist only the endpoint, not the remote resource name.
    if "://" in source:
        try:
            parsed = urlsplit(source)
            hostname = parsed.hostname
            if not hostname:
                return "remote-source"
            if ":" in hostname:
                hostname = f"[{hostname}]"
            netloc = hostname if parsed.port is None else f"{hostname}:{parsed.port}"
            return urlunsplit((parsed.scheme, netloc, "", "", ""))
        except ValueError:
            return "remote-source"
    return Path(source).name or "local-source"


def _merge_same_phase(left: dict[str, Any] | None, right: dict[str, Any]) -> dict[str, Any]:
    """Merge repeated appearances of one logical phase and keep best choices."""
    if left is None:
        return dict(right)
    left_details = left.get("details", {})
    right_details = right.get("details", {})
    left_rank = (
        len(left_details.get("selected_positions", [])),
        int(left.get("at_ms", 0)),
        float(left.get("score", 0.0)),
    )
    right_rank = (
        len(right_details.get("selected_positions", [])),
        int(right.get("at_ms", 0)),
        float(right.get("score", 0.0)),
    )
    detail_source = right if right_rank >= left_rank else left
    score_source = (
        right if float(right.get("score", 0.0)) >= float(left.get("score", 0.0)) else left
    )
    result = dict(score_source)
    result["details"] = dict(detail_source.get("details", {}))
    if str(result.get("label")) == "starting_hand":
        initial_sources = [
            details
            for details in (left_details, right_details)
            if details.get("initial_hand_cards")
        ]
        final_sources = [
            details for details in (left_details, right_details) if details.get("final_hand_cards")
        ]
        if initial_sources:
            initial = min(
                initial_sources,
                key=lambda details: int(details.get("initial_hand_at_ms", 0)),
            )
            result["details"]["initial_hand_cards"] = list(initial["initial_hand_cards"])
            result["details"]["initial_hand_at_ms"] = int(
                initial.get("initial_hand_at_ms", detail_source.get("at_ms", 0))
            )
            if "_initial_hand_proof_frame" in left:
                result["_initial_hand_proof_frame"] = left["_initial_hand_proof_frame"]
            elif "_initial_hand_proof_frame" in right:
                result["_initial_hand_proof_frame"] = right["_initial_hand_proof_frame"]
        if final_sources:
            final = max(
                final_sources,
                key=lambda details: int(details.get("final_hand_at_ms", 0)),
            )
            result["details"]["final_hand_cards"] = list(final["final_hand_cards"])
            result["details"]["final_hand_at_ms"] = int(
                final.get("final_hand_at_ms", detail_source.get("at_ms", 0))
            )
            if "_final_hand_proof_frame" in right:
                result["_final_hand_proof_frame"] = right["_final_hand_proof_frame"]
            elif "_final_hand_proof_frame" in left:
                result["_final_hand_proof_frame"] = left["_final_hand_proof_frame"]
    result["at_ms"] = int(detail_source.get("at_ms", score_source.get("at_ms", 0)))
    if "_proof_frame" in detail_source:
        result["_proof_frame"] = detail_source["_proof_frame"]
    result["start_ms"] = min(int(left["start_ms"]), int(right["start_ms"]))
    result["end_ms"] = max(int(left["end_ms"]), int(right["end_ms"]))
    result["samples"] = int(left.get("samples", 1)) + int(right.get("samples", 1))
    return result


class MatchRecorder:
    def __init__(
        self,
        *,
        output_directory: Path,
        journal_path: Path,
        session_id: str,
        match_number: int,
        match_id: str | None = None,
        observer_id: str,
        opponent_id: str,
        source: str,
        fps: float,
        boundary: BoundaryEvent,
        catalog: CardCatalog | None = None,
        battle_counter_available: bool = True,
        proof_report: bool = False,
    ):
        self.output_directory = output_directory
        self.journal_path = journal_path
        self.observer_id = observer_id
        self.opponent_id = opponent_id
        self.match_id = match_id or f"{session_id}-match-{match_number:04d}"
        self.round_number = 0
        self.semantic_phase = "setup"
        self.current_battle_index = 1
        self.current_battle_total: int | None = None
        self.current_battle_round_starts = 0
        self._battle_candidate: tuple[int, int] | None = None
        self._battle_candidate_count = 0
        self._field_dice_candidate: tuple[str, ...] | None = None
        self._field_dice_candidate_count = 0
        self._field_dice_candidate_at_ms: int | None = None
        self._field_dice_max_gap_ms = max(750, round(2000 / fps))
        self._last_field_dice: tuple[str, ...] | None = None
        self._last_field_observation_ms = -1000
        self._last_roster_observation_ms = -10_000
        self._identified_characters: dict[tuple[str, int], str] = {}
        self._roster_vote_history: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self._identified_character_promotion_metadata: dict[tuple[str, int], dict[str, float]] = {}
        self._opponent_slot_visibility_observations: dict[int, int] = {0: 0, 1: 0, 2: 0}
        self._roster_unresolved_logged = False
        self._last_primary_card_ms: dict[str, int] = {}
        self._last_primary_card_identity: dict[str, str] = {}
        self._last_tuning_ms = -10_000
        self._hand_candidate: int | None = None
        self._hand_candidate_count = 0
        self._hand_candidate_at_ms: int | None = None
        self._hand_candidate_geometry: tuple[float, ...] | None = None
        self._hand_candidate_observations: list[list[dict[str, Any]]] = []
        self._last_hand_snapshot: tuple[str, ...] | None = None
        self.pending_starting_hand: dict[str, Any] | None = None
        self.pending_round_reroll: dict[str, Any] | None = None
        self.pending_localized_phase_banner: dict[str, Any] | None = None
        self.closed = False
        self.last_at_ms = boundary.at_ms
        self.catalog = catalog
        source_path = Path(source).expanduser()
        self._proof_source_path = source_path.resolve() if source_path.is_file() else None
        self._proof_source_stat = (
            self._proof_source_path.stat() if self._proof_source_path is not None else None
        )
        self.proof_report = proof_report
        self.proof_path: Path | None = None
        self._proof_frames: dict[int, Path] = {}
        self._analyzed_frames_digest = hashlib.sha256()
        self._analyzed_frame_count = 0
        self._proof_temporary = (
            tempfile.TemporaryDirectory(prefix=f"{self.match_id}-proof-", dir=output_directory)
            if proof_report
            else None
        )
        automatic_coverage = [
            "match boundaries",
            "phase screens",
            "mulligan positions and fingerprints",
            "visible local Starting Hand cards and catalog candidates",
            "own dice faces",
            "own reroll selection",
            "action-field dice timeline",
            "own victory result",
            "large card presentations and unresolved visual fingerprints",
            "field character fingerprints and catalog-backed English identities",
        ]
        unavailable_coverage = [
            "card play without a confirmed visual identity",
            "damage and healing",
            "HP and energy",
            "draw and discard",
            "statuses, summons and supports",
        ]
        if battle_counter_available:
            automatic_coverage.append("multi-battle fixed-position numeric glyphs when visible")
        else:
            unavailable_coverage.append("multi-battle numeric counter (tesseract unavailable)")
        self.writer = LedgerWriter(
            {
                "schema_version": 3,
                "match_id": self.match_id,
                "observer_id": observer_id,
                "opponent_id": opponent_id,
                "source": {
                    "kind": "stream",
                    "uri": _safe_source_label(source),
                    "analysis_fps": fps,
                },
                "catalog": catalog.summary() if catalog is not None else None,
                "players": _players(observer_id, opponent_id),
                "detector": {
                    "name": "gil-stream-context",
                    "version": "1.0.0rc1",
                    "battle_counter_available": battle_counter_available,
                    "battle_counter_method": "image geometry with optional tesseract OCR",
                },
                "boundary": {
                    "start_confirmed_ms": boundary.at_ms,
                    "field_present_since_ms": boundary.observed_since_ms,
                    "start_reason": boundary.reason,
                },
                "coverage": {
                    "automatic": automatic_coverage,
                    "not_yet_automatic": unavailable_coverage,
                    "grade": "bootstrap_incomplete",
                },
            }
        )
        event = self.writer.append(
            at_ms=boundary.at_ms,
            kind="match_started",
            payload={"reason": boundary.reason, "observed_since_ms": boundary.observed_since_ms},
        )
        self._journal("match_started", boundary.at_ms, {"match_id": self.match_id, "event": event})
        battle_event = self.writer.append(
            at_ms=boundary.at_ms,
            kind="battle_started",
            payload={"index": 1, "total": None, "inferred": True, "entered_during_round": 0},
        )
        self._journal("event", boundary.at_ms, {"match_id": self.match_id, "event": battle_event})

    def _is_duplicate_side_identity(self, side: str, slot: int, entity_id: str) -> bool:
        return any(
            known_side == side and known_slot != slot and known_id == entity_id
            for (known_side, known_slot), known_id in self._identified_characters.items()
        )

    def _maybe_promote_character_consensus(
        self,
        *,
        at_ms: int,
        key: tuple[str, int],
        actor: str,
        visual_hash: str,
        top_candidate: dict[str, Any],
        evidence: str,
        strict_early_consensus: bool = False,
    ) -> bool:
        # If this key is already identified, normally keep it frozen.
        # However, allow replacement when substantially stronger new evidence
        # appears to correct earlier mistaken promotions (avoids early freeze).
        existing_id = self._identified_characters.get(key)
        history = self._roster_vote_history.setdefault(key, [])
        history.append(dict(top_candidate))
        del history[:-30]
        recent_history = history[-5:]
        if existing_id is not None:
            incoming_id = str(top_candidate.get("entity_id"))
            if incoming_id == existing_id:
                return True
            incoming = [
                candidate
                for candidate in recent_history
                if str(candidate.get("entity_id")) == incoming_id
            ]
            incoming_count = len(incoming)
            existing_count = sum(
                1 for candidate in recent_history if str(candidate.get("entity_id")) == existing_id
            )
            incoming_average_score = sum(
                float(candidate.get("consensus_score", 0.0)) for candidate in incoming
            ) / max(1, incoming_count)
            incoming_average_confidence = sum(
                float(candidate.get("confidence", 0.0)) for candidate in incoming
            ) / max(1, incoming_count)
            existing_metadata = self._identified_character_promotion_metadata.get(key, {})
            existing_votes = int(existing_metadata.get("vote_count", 999))
            existing_average_score = float(existing_metadata.get("average_score", 1.0))
            existing_average_confidence = float(existing_metadata.get("average_confidence", 1.0))
            existing_was_weak = (
                existing_votes < 3
                and existing_average_confidence < 0.80
                and existing_average_score < 0.30
            )
            replacement_is_stronger = (
                incoming_count >= 4
                and incoming_count > existing_count
                and incoming_count > existing_votes
                and incoming_average_confidence >= 0.78
                and incoming_average_score >= 0.25
                and incoming_average_score >= existing_average_score
            )
            if not (existing_was_weak and replacement_is_stronger):
                return True
        if len(recent_history) < 3:
            return False

        voting_history = recent_history
        counts: dict[str, int] = {}
        score_totals: dict[str, float] = {}
        names: dict[str, str] = {}
        confidences: dict[str, list[float]] = {}
        for candidate in voting_history:
            candidate_id = str(candidate["entity_id"])
            counts[candidate_id] = counts.get(candidate_id, 0) + 1
            score_totals[candidate_id] = score_totals.get(candidate_id, 0.0) + float(
                candidate.get("consensus_score", candidate.get("confidence", 0.0))
            )
            names[candidate_id] = str(candidate["name_en"])
            confidences.setdefault(candidate_id, []).append(float(candidate.get("confidence", 0.0)))
        ordered = sorted(
            counts,
            key=lambda candidate_id: (
                counts[candidate_id],
                score_totals[candidate_id],
                candidate_id,
            ),
            reverse=True,
        )
        best_id = ordered[0]
        best_count = counts[best_id]
        second_count = counts[ordered[1]] if len(ordered) > 1 else 0
        average_score = score_totals[best_id] / best_count
        average_confidence = sum(confidences[best_id]) / len(confidences[best_id])
        vote_share = best_count / len(voting_history)
        strong_consensus = (
            best_count >= (3 if strict_early_consensus else 2)
            and best_count > second_count
            and vote_share >= 0.4
            and average_score >= 0.25
            and (
                average_confidence >= 0.80
                or average_score >= 0.30
                or (
                    strict_early_consensus
                    and best_count >= 3
                    and vote_share == 1.0
                    and average_confidence >= 0.78
                )
            )
        )
        repeated_low_contrast_consensus = (
            key[0] == "opponent"
            and best_count >= 4
            and best_count > second_count
            and vote_share >= 0.8
            and average_confidence >= 0.775
            and average_score >= 0.12
        )
        recent_consensus = strong_consensus or repeated_low_contrast_consensus
        if recent_consensus and (
            best_count > 2 or average_confidence >= 0.80 or average_score >= 0.30
        ):
            promotion_samples = len(voting_history)
        else:
            sustained_counts = Counter(str(candidate["entity_id"]) for candidate in history)
            sustained_best_id, sustained_best_count = sustained_counts.most_common(1)[0]
            sustained_second_count = (
                sustained_counts.most_common(2)[1][1] if len(sustained_counts) > 1 else 0
            )
            sustained = [
                candidate
                for candidate in history
                if str(candidate["entity_id"]) == sustained_best_id
            ]
            sustained_average_score = (
                sum(float(candidate.get("consensus_score", 0.0)) for candidate in sustained)
                / sustained_best_count
            )
            sustained_average_confidence = (
                sum(float(candidate.get("confidence", 0.0)) for candidate in sustained)
                / sustained_best_count
            )
            sustained_runner_up_score = 0.0
            if sustained_second_count:
                runner_up_id = sustained_counts.most_common(2)[1][0]
                runner_up = [
                    candidate
                    for candidate in history
                    if str(candidate["entity_id"]) == runner_up_id
                ]
                sustained_runner_up_score = (
                    sum(float(candidate.get("consensus_score", 0.0)) for candidate in runner_up)
                    / sustained_second_count
                )
            sustained_vote_share = sustained_best_count / len(history)
            sustained_consensus = (
                len(history) >= 12
                and sustained_best_count >= 8
                and sustained_best_count > sustained_second_count
                and (
                    sustained_vote_share >= 0.5
                    or (
                        sustained_vote_share >= 1 / 3
                        and sustained_average_score - sustained_runner_up_score >= 0.10
                    )
                )
                and sustained_average_confidence >= 0.775
                and sustained_average_score >= 0.20
            )
            if not sustained_consensus:
                return False
            best_id = sustained_best_id
            best_count = sustained_best_count
            average_score = sustained_average_score
            average_confidence = sustained_average_confidence
            names[best_id] = str(sustained[-1]["name_en"])
            promotion_samples = len(history)
        if self._is_duplicate_side_identity(key[0], key[1], best_id):
            return False
        self._identified_characters[key] = best_id
        # Track promotion metadata for future replacement decisions
        self._identified_character_promotion_metadata[key] = {
            "vote_count": best_count,
            "average_score": average_score,
            "average_confidence": average_confidence,
        }
        header_catalog = self.writer.header.get("catalog")
        catalog_revision = (
            str(header_catalog.get("revision", "")) if isinstance(header_catalog, dict) else ""
        )
        self._append(
            at_ms=at_ms,
            kind="character_identified",
            actor=actor,
            payload={
                "slot": key[1],
                "character_id": best_id,
                "name_en": names[best_id],
                "visual_hash": visual_hash,
                "catalog_revision": catalog_revision,
                "resolution": "temporal_multiview_consensus",
                "battle_index": self.current_battle_index,
                "samples": promotion_samples,
                "vote_count": best_count,
            },
            confidence=min(0.95, max(0.70, average_confidence)),
            evidence=[evidence],
        )
        return True

    def _get_opponent_visible_slots(self) -> set[int]:
        """
        Detect which opponent slots are actually visible based on observation patterns.
        Returns set of visible slot indices (typically {0, 1} for PvE, {0, 1, 2} for PvP).

        Detection strategy: In PvE, only 2 opponent slots are visible. We detect this by
        checking if slot 2 observations are dramatically lower than slots 0-1, using a
        conservative threshold to catch visibility patterns early.
        """
        # Need at least 2 observations to distinguish patterns
        total_obs = sum(self._opponent_slot_visibility_observations.values())
        if total_obs < 2:
            # Too early to tell
            return {0, 1, 2}

        # Check observation distribution across all slots
        slot_0_obs = self._opponent_slot_visibility_observations.get(0, 0)
        slot_1_obs = self._opponent_slot_visibility_observations.get(1, 0)
        slot_2_obs = self._opponent_slot_visibility_observations.get(2, 0)

        # If slots 0 and 1 are regularly observed but slot 2 is never observed, it's PvE
        if slot_0_obs > 0 and slot_1_obs > 0 and slot_2_obs == 0:
            return {0, 1}

        # Also check if slot 2 is very rarely observed compared to the average of slots 0-1
        avg_visible = (slot_0_obs + slot_1_obs) / 2 if (slot_0_obs + slot_1_obs) > 0 else 0
        if avg_visible > 0 and slot_2_obs <= avg_visible * 0.05:
            # Slot 2 is in <5% of observations while slots 0-1 are well-represented
            return {0, 1}

        return {0, 1, 2}

    def record_character_roster(
        self,
        at_ms: int,
        roster: list[dict[str, Any]],
        frame: np.ndarray | None = None,
    ) -> None:
        if self.closed or at_ms - self._last_roster_observation_ms < 10_000:
            return
        self._last_roster_observation_ms = at_ms
        self.record_proof_frame(at_ms, frame)
        evidence = self.writer.observe(
            at_ms=at_ms,
            kind="character_roster",
            value={"source": "main_field", "slots": roster},
            confidence=0.8,
            detector="fixed-slot-visual-hash-v1",
        )
        self._journal(
            "observation",
            at_ms,
            {"match_id": self.match_id, "kind": "character_roster", "evidence": evidence},
        )
        unresolved = []
        for item in roster:
            side = str(item["actor_side"])
            slot = int(item["slot"])
            key = (side, slot)
            match = item.get("match")

            # Track visibility observations for opponent slots
            if side == "opponent":
                self._opponent_slot_visibility_observations[slot] = (
                    self._opponent_slot_visibility_observations.get(slot, 0) + 1
                )

                # Check if this slot should be marked as invisible based on visibility pattern
                visible_slots = self._get_opponent_visible_slots()
                if slot not in visible_slots:
                    # This opponent slot is not visible - mark as unresolved with reason
                    unresolved.append(
                        {
                            "actor_side": side,
                            "slot": slot,
                            "visual_hash": item["visual_hash"],
                            "candidates": list(item.get("candidates", [])),
                            "visibility_reason": "opponent_slot_not_visible",
                        }
                    )
                    continue

            # If already identified, check if we should correct based on temporal consensus
            if key in self._identified_characters:
                # Only attempt correction if we have candidates (no direct match)
                if match is None:
                    candidates = list(item.get("candidates", []))
                    actor = self.observer_id if side == "player" else self.opponent_id
                    if candidates and self._maybe_promote_character_consensus(
                        at_ms=at_ms,
                        key=key,
                        actor=actor,
                        visual_hash=str(item["visual_hash"]),
                        top_candidate=dict(candidates[0]),
                        evidence=evidence,
                        strict_early_consensus=(side == "player" and item.get("layout") == "tall"),
                    ):
                        continue
                # Otherwise just skip this slot
                continue

            if match is None:
                candidates = list(item.get("candidates", []))
                actor = self.observer_id if side == "player" else self.opponent_id
                if candidates and self._maybe_promote_character_consensus(
                    at_ms=at_ms,
                    key=key,
                    actor=actor,
                    visual_hash=str(item["visual_hash"]),
                    top_candidate=dict(candidates[0]),
                    evidence=evidence,
                    strict_early_consensus=(side == "player" and item.get("layout") == "tall"),
                ):
                    continue
                unresolved.append(
                    {
                        "actor_side": side,
                        "slot": slot,
                        "visual_hash": item["visual_hash"],
                        "candidates": candidates,
                    }
                )
                continue
            entity_id = str(match["entity_id"])
            if self._is_duplicate_side_identity(side, slot, entity_id):
                continue
            self._identified_characters[key] = entity_id
            actor = self.observer_id if side == "player" else self.opponent_id
            self._append(
                at_ms=at_ms,
                kind="character_identified",
                actor=actor,
                payload={
                    "slot": slot,
                    "character_id": entity_id,
                    "name_en": str(match["name_en"]),
                    "visual_hash": item["visual_hash"],
                    "catalog_revision": str(match["catalog_revision"]),
                    "battle_index": self.current_battle_index,
                },
                confidence=float(match["confidence"]),
                evidence=[evidence],
            )
        if unresolved and not self._roster_unresolved_logged:
            self._roster_unresolved_logged = True

            # Separate visibility-based unresolved from catalog-based
            visibility_unresolved = [u for u in unresolved if u.get("visibility_reason")]
            catalog_unresolved = [u for u in unresolved if not u.get("visibility_reason")]

            # Log catalog-related unresolved items
            if catalog_unresolved:
                self._append(
                    at_ms=at_ms,
                    kind="observation_unresolved",
                    payload={
                        "category": "character_roster",
                        "reason": "catalog_identity_not_confirmed",
                        "slots": [
                            {k: v for k, v in u.items() if k != "visibility_reason"}
                            for u in catalog_unresolved
                        ],
                    },
                    confidence=0.8,
                    evidence=[evidence],
                )

            # Log visibility-based unresolved items separately
            if visibility_unresolved:
                self._append(
                    at_ms=at_ms,
                    kind="observation_unresolved",
                    payload={
                        "category": "character_roster",
                        "reason": "opponent_slot_not_visible",
                        "description": "Opponent slot is not visible in the current battle UI (PvE or limited display)",
                        "slots": [
                            {k: v for k, v in u.items() if k != "visibility_reason"}
                            for u in visibility_unresolved
                        ],
                    },
                    confidence=0.8,
                    evidence=[evidence],
                )

    def record_action_banner(self, episode: dict[str, Any]) -> None:
        if self.closed:
            return
        at_ms = int(episode["at_ms"])
        region = ([89 / 772, 86 / 360, 264 / 772, 126 / 360]
                  if episode["side"] == "left"
                  else [480 / 772, 86 / 360, 656 / 772, 126 / 360])
        evidence = self.writer.observe(
            at_ms=at_ms, kind="action_banner", value=episode,
            confidence=float(episode["confidence"]), detector="skill-banner-v1",
            region=region,
        )
        self._journal("observation", at_ms, {
            "match_id": self.match_id, "kind": "action_banner", "evidence": evidence,
        })

    def record_card_presentation(self, segment: dict[str, Any]) -> None:
        if self.closed:
            return
        at_ms = int(segment["at_ms"])
        self.record_proof_frame(at_ms, segment.get("_proof_frame"))
        evidence = self.writer.observe(
            at_ms=at_ms,
            kind="card_presentation",
            value={key: value for key, value in segment.items() if key != "_proof_frame"},
            confidence=float(segment["score"]),
            detector="large-card-presentation-v1",
            region=list(segment["region"]),
        )
        self._journal(
            "observation",
            at_ms,
            {"match_id": self.match_id, "kind": "card_presentation", "evidence": evidence},
        )
        match = segment.get("match")
        actor = self.observer_id if segment.get("actor_side") == "player" else self.opponent_id
        previous_primary_ms = self._last_primary_card_ms.get(actor)
        identity = str(match["entity_id"]) if match is not None else ""
        repeated_identity = (
            bool(identity) and self._last_primary_card_identity.get(actor) == identity
        )
        if previous_primary_ms is not None and (
            at_ms - previous_primary_ms <= 3500
            or (repeated_identity and at_ms - previous_primary_ms <= 5000)
        ):
            self._append(
                at_ms=at_ms,
                kind="observation_unresolved",
                actor=actor,
                payload={
                    "category": "card_effect_followup",
                    "candidate_action": "effect_resolution_or_draw_animation",
                    "actor_side": segment.get("actor_side"),
                    "reason": "within_previous_card_resolution_window",
                    "previous_primary_at_ms": previous_primary_ms,
                    "visual_hash": segment.get("visual_hash"),
                    "candidates": segment.get("candidates", []),
                },
                confidence=float(segment["score"]),
                evidence=[evidence],
            )
            return
        self._last_primary_card_ms[actor] = at_ms
        self._last_primary_card_identity[actor] = identity
        if match is not None and self.catalog is not None:
            event = self.writer.append_card_played(
                at_ms=at_ms,
                actor=actor,
                card_id=str(match["entity_id"]),
                catalog=self.catalog,
                confidence=min(float(segment["score"]), float(match["confidence"])),
                evidence=[evidence],
                extra_payload={
                    "recognition_source": "large_card_presentation",
                    "visual_hash": segment.get("visual_hash"),
                },
            )
            self._journal("event", at_ms, {"match_id": self.match_id, "event": event})
            return
        self._append(
            at_ms=at_ms,
            kind="observation_unresolved",
            actor=actor,
            payload={
                "category": "card_action",
                "candidate_action": "card_play_or_card_effect",
                "actor_side": segment.get("actor_side"),
                "reason": "catalog_identity_not_confirmed",
                "visual_hash": segment.get("visual_hash"),
                "candidates": segment.get("candidates", []),
            },
            confidence=float(segment["score"]),
            evidence=[evidence],
        )

    def _confirmed_tuning_hand_decrease(self, segment: dict[str, Any]) -> bool:
        start_ms = int(segment.get("start_ms", segment["at_ms"]))
        end_ms = int(segment.get("end_ms", segment["at_ms"]))
        for event in reversed(self.writer.events):
            event_at_ms = int(event["at_ms"])
            if event_at_ms < start_ms:
                continue
            if event_at_ms > end_ms + 2500:
                continue
            if event.get("kind") != "observation_unresolved":
                continue
            if event.get("actor") != self.observer_id:
                continue
            payload = event.get("payload", {})
            if payload.get("category") != "hand_count_decrease":
                continue
            observed_count = int(payload.get("observed_count", -1))
            if any(
                snapshot.get("kind") == "hand_snapshot"
                and snapshot.get("actor") == self.observer_id
                and int(snapshot["at_ms"]) == event_at_ms
                and int(snapshot.get("payload", {}).get("observed_count", -2)) == observed_count
                for snapshot in self.writer.events
            ):
                return True
        return False

    def record_elemental_tuning(self, segment: dict[str, Any]) -> None:
        if self.closed:
            return
        at_ms = int(segment["at_ms"])
        if at_ms - self._last_tuning_ms <= 3500:
            return
        self._last_tuning_ms = at_ms
        self.record_proof_frame(at_ms, segment.get("_proof_frame"))
        evidence = self.writer.observe(
            at_ms=at_ms,
            kind="elemental_tuning_presentation",
            value={key: value for key, value in segment.items() if key != "_proof_frame"},
            confidence=float(segment["score"]),
            detector="elemental-tuning-card-v1",
            region=list(segment["region"]),
        )
        self._journal(
            "observation",
            at_ms,
            {
                "match_id": self.match_id,
                "kind": "elemental_tuning_presentation",
                "evidence": evidence,
            },
        )
        if not self._confirmed_tuning_hand_decrease(segment):
            self._append(
                at_ms=at_ms,
                kind="observation_unresolved",
                actor=self.observer_id,
                payload={
                    "category": "card_tuning_preview",
                    "candidate_action": "card_tuning",
                    "reason": "completion_not_confirmed",
                    "visual_hash": segment.get("visual_hash"),
                    "candidates": segment.get("candidates", []),
                },
                visibility="private",
                confidence=float(segment["score"]),
                evidence=[evidence],
            )
            return
        visible_hand = self.writer.state["players"][self.observer_id].get("visible_hand", [])
        allowed_ids = {
            str(candidate.get("entity_id"))
            for card in visible_hand
            if isinstance(card, dict)
            for candidate in card.get("candidates", [])
            if candidate.get("entity_id")
        }
        allowed_ids.update(
            str(card.get("match", {}).get("entity_id"))
            for card in visible_hand
            if isinstance(card, dict) and card.get("match", {}).get("entity_id")
        )
        match = segment.get("match")
        if match is not None and str(match.get("entity_id")) not in allowed_ids:
            match = None
        if match is None:
            constrained = next(
                (
                    candidate
                    for candidate in segment.get("candidates", [])
                    if str(candidate.get("entity_id")) in allowed_ids
                    and float(candidate.get("confidence", 0.0)) >= 0.82
                ),
                None,
            )
            if constrained is not None:
                match = {
                    **constrained,
                    "resolution": "visible_hand_constrained_tuning",
                }
        if match is not None and self.catalog is not None:
            payload = self.catalog.played_card_payload(str(match["entity_id"]))
            payload.update(
                {
                    "recognition_source": "elemental_tuning_presentation",
                    "visual_hash": segment.get("visual_hash"),
                    "resolution": match.get("resolution", "visual_match"),
                    "state_already_reconciled": True,
                }
            )
            self._append(
                at_ms=at_ms,
                kind="card_tuned",
                actor=self.observer_id,
                payload=payload,
                visibility="private",
                confidence=min(float(segment["score"]), float(match["confidence"])),
                evidence=[evidence],
            )
            return
        self._append(
            at_ms=at_ms,
            kind="card_tuned",
            actor=self.observer_id,
            payload={
                "count": 1,
                "identity_status": "unresolved",
                "recognition_source": "elemental_tuning_presentation",
                "visual_hash": segment.get("visual_hash"),
                "state_already_reconciled": True,
            },
            visibility="private",
            confidence=float(segment["score"]),
            evidence=[evidence],
        )
        self._append(
            at_ms=at_ms,
            kind="observation_unresolved",
            actor=self.observer_id,
            payload={
                "category": "card_tuning",
                "reason": "catalog_identity_not_confirmed",
                "visual_hash": segment.get("visual_hash"),
                "candidates": segment.get("candidates", []),
            },
            visibility="private",
            confidence=float(segment["score"]),
            evidence=[evidence],
        )

    @staticmethod
    def _hand_fingerprint(cards: list[dict[str, Any]]) -> tuple[str, ...]:
        return tuple(
            str(item.get("match", {}).get("entity_id") or "unresolved")
            for item in sorted(cards, key=lambda item: int(item.get("slot", -1)))
        )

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

    def _aggregate_action_hand_observations(self) -> list[dict[str, Any]]:
        """Aggregate catalog rankings without treating rank jitter as geometry jitter."""
        if not self._hand_candidate_observations:
            return []
        latest = [dict(card) for card in self._hand_candidate_observations[-1]]
        observations_by_slot: dict[int, list[dict[str, Any]]] = {}
        for observation in self._hand_candidate_observations:
            for card in observation:
                observations_by_slot.setdefault(int(card.get("slot", -1)), []).append(card)

        for card in latest:
            slot = int(card.get("slot", -1))
            candidate_stats: dict[str, dict[str, Any]] = {}
            for observed in observations_by_slot.get(slot, []):
                candidates = list(observed.get("candidates", []))
                for rank, candidate in enumerate(candidates):
                    entity_id = str(candidate.get("entity_id", ""))
                    if not entity_id:
                        continue
                    stats = candidate_stats.setdefault(
                        entity_id,
                        {
                            "candidate": dict(candidate),
                            "votes": 0,
                            "top_votes": 0,
                            "rank_score": 0,
                            "rank_total": 0,
                            "confidences": [],
                            "view_votes": 0,
                        },
                    )
                    stats["votes"] += 1
                    stats["top_votes"] += int(rank == 0)
                    stats["rank_score"] += len(candidates) - rank
                    stats["rank_total"] += rank
                    stats["confidences"].append(float(candidate.get("confidence", 0.0)))
                    stats["view_votes"] = max(
                        int(stats["view_votes"]),
                        int(candidate.get("view_votes", 0)),
                    )
                    if float(candidate.get("confidence", 0.0)) > float(
                        stats["candidate"].get("confidence", 0.0)
                    ):
                        stats["candidate"] = dict(candidate)

            ordered = sorted(
                candidate_stats.values(),
                key=lambda stats: (
                    int(stats["votes"]),
                    int(stats["top_votes"]),
                    int(stats["rank_score"]),
                    sum(stats["confidences"]) / len(stats["confidences"]),
                    str(stats["candidate"].get("entity_id", "")),
                ),
                reverse=True,
            )
            aggregated: list[dict[str, Any]] = []
            for stats in ordered:
                candidate = dict(stats["candidate"])
                candidate["confidence"] = sum(stats["confidences"]) / len(stats["confidences"])
                candidate["temporal_votes"] = int(stats["votes"])
                candidate["temporal_top_votes"] = int(stats["top_votes"])
                candidate["temporal_average_rank"] = float(stats["rank_total"]) / int(
                    stats["votes"]
                )
                candidate["view_votes"] = int(stats["view_votes"])
                aggregated.append(candidate)
            card["candidates"] = aggregated
        return latest

    def _local_card_action_seen_in_current_battle(self, at_ms: int) -> bool:
        for event in reversed(self.writer.events):
            if int(event["at_ms"]) > at_ms:
                continue
            if event.get("kind") == "battle_started":
                return False
            if event.get("actor") == self.observer_id and event.get("kind") in {
                "card_played",
                "card_tuned",
            }:
                return True
        return False

    def _reconcile_action_hand(
        self,
        cards: list[dict[str, Any]],
        *,
        at_ms: int,
    ) -> list[dict[str, Any]]:
        """Globally assign prior identities to partial, ordered hand artwork."""
        player = self.writer.state["players"][self.observer_id]
        known_cards = [
            card
            for card in player.get("visible_hand", [])
            if isinstance(card, dict) and card.get("match", {}).get("entity_id")
        ]
        result = [dict(card) for card in cards]
        if not known_cards or not result:
            return result

        # A private dummy column per known card allows stale identities to be
        # dropped instead of forcing every old name onto an unrelated crop.
        dummy_score = 0.28
        scores = np.full(
            (len(known_cards), len(result) + len(known_cards)),
            dummy_score,
            dtype=np.float64,
        )
        candidate_by_pair: dict[tuple[int, int], dict[str, Any]] = {}
        old_span = max(1, len(known_cards) - 1)
        new_span = max(1, len(result) - 1)
        for old_index, known in enumerate(known_cards):
            known_match = known.get("match", {})
            entity_id = str(known_match.get("entity_id", ""))
            old_hash = str(known.get("visual_hash", ""))
            for new_index, observed in enumerate(result):
                candidates = list(observed.get("candidates", []))
                candidate = next(
                    (item for item in candidates if str(item.get("entity_id", "")) == entity_id),
                    None,
                )
                if candidate is None:
                    scores[old_index, new_index] = -1.0
                    continue
                rank = candidates.index(candidate)
                confidence = float(candidate.get("confidence", 0.0))
                catalog_score = max(0.0, confidence - 0.75) * 3.0
                rank_bonus = max(0.0, 0.06 - 0.005 * rank)
                position_delta = abs(old_index / old_span - new_index / new_span)
                position_bonus = 0.08 * max(0.0, 1.0 - position_delta)
                hash_bonus = 0.0
                new_hash = str(observed.get("visual_hash", ""))
                try:
                    distance = hamming_distance(old_hash, new_hash)
                except ValueError:
                    distance = 64
                if distance <= 28:
                    hash_bonus = 0.25 * (28 - distance) / 28
                scores[old_index, new_index] = (
                    catalog_score + rank_bonus + position_bonus + hash_bonus
                )
                candidate_by_pair[(old_index, new_index)] = candidate

        rows, columns = linear_sum_assignment(-scores)
        assigned_old: set[int] = set()
        assigned_new: set[int] = set()
        for old_index, new_index in zip(rows.tolist(), columns.tolist(), strict=True):
            if new_index >= len(result) or scores[old_index, new_index] <= dummy_score:
                continue
            candidate = candidate_by_pair[(old_index, new_index)]
            assigned_old.add(old_index)
            assigned_new.add(new_index)
            result[new_index]["match"] = {
                "entity_id": str(candidate["entity_id"]),
                "entity_kind": str(candidate["entity_kind"]),
                "name_en": str(candidate["name_en"]),
                "distance": int(candidate["distance"]),
                "confidence": float(candidate["confidence"]),
                "catalog_revision": str(
                    candidate.get(
                        "catalog_revision",
                        (self.writer.header.get("catalog") or {}).get("revision", ""),
                    )
                ),
                "resolution": "global_known_hand_assignment",
                "assignment_score": round(float(scores[old_index, new_index]), 6),
            }

        # Immediately after a confirmed local removal, an unchanged visible
        # count represents the same identity multiset. Carry only that exact
        # state across noisy crops; a draw or a different count invalidates it.
        latest_hand_transition = next(
            (
                event
                for event in reversed(self.writer.events)
                if int(event["at_ms"]) <= at_ms
                and event.get("actor") == self.observer_id
                and event.get("kind") in {"card_played", "card_tuned", "cards_drawn"}
            ),
            None,
        )
        continuity_is_credible = (
            len(result) == len(known_cards)
            and latest_hand_transition is not None
            and latest_hand_transition["kind"] in {"card_played", "card_tuned"}
            and 0
            <= at_ms - int(latest_hand_transition["at_ms"])
            <= _HAND_STATE_CONTINUITY_WINDOW_MS
        )
        if continuity_is_credible:
            remaining_old = [
                index for index in range(len(known_cards)) if index not in assigned_old
            ]
            remaining_new = [index for index in range(len(result)) if index not in assigned_new]
            if remaining_old:
                continuity_scores = np.asarray(
                    [
                        [
                            abs(old_index / old_span - new_index / new_span)
                            for new_index in remaining_new
                        ]
                        for old_index in remaining_old
                    ],
                    dtype=np.float64,
                )
                continuity_rows, continuity_columns = linear_sum_assignment(continuity_scores)
                for row, column in zip(
                    continuity_rows.tolist(),
                    continuity_columns.tolist(),
                    strict=True,
                ):
                    old_index = remaining_old[row]
                    new_index = remaining_new[column]
                    previous_match = dict(known_cards[old_index]["match"])
                    previous_match["resolution"] = "stable_hand_state_continuity"
                    result[new_index]["match"] = previous_match
        return result

    def _resolve_new_action_identities(
        self,
        cards: list[dict[str, Any]],
        *,
        samples: int,
    ) -> list[dict[str, Any]]:
        """Confirm newly visible cards based on evidence strength and sample count.

        With 2+ samples: allow identification at standard confidence thresholds.
        With 1 sample: only identify if confidence is very high (0.85+) and margin is strong (0.02+).
        """
        result = [dict(card) for card in cards]
        revision = str((self.writer.header.get("catalog") or {}).get("revision", ""))
        unresolved = [card for card in result if not card.get("match", {}).get("entity_id")]
        top_counts: dict[str, int] = {}
        for card in unresolved:
            candidates = list(card.get("candidates", []))
            if candidates:
                entity_id = str(candidates[0].get("entity_id", ""))
                if entity_id:
                    top_counts[entity_id] = top_counts.get(entity_id, 0) + 1
        asserted_counts: dict[str, int] = {}
        for card in result:
            entity_id = str(card.get("match", {}).get("entity_id", ""))
            if entity_id:
                asserted_counts[entity_id] = asserted_counts.get(entity_id, 0) + 1
        for card in result:
            if card.get("match", {}).get("entity_id"):
                continue
            candidates = list(card.get("candidates", []))
            if len(candidates) < 2:
                continue
            best, second = candidates[:2]
            confidence = float(best.get("confidence", 0.0))
            margin = confidence - float(second.get("confidence", 0.0))
            entity_id = str(best.get("entity_id", ""))
            collision = top_counts.get(entity_id, 0) > 1

            # Stricter requirements for single-sample identifications
            if samples < 2:
                if confidence < 0.76 or margin < 0.0001 or asserted_counts.get(entity_id, 0) >= 2:
                    continue
            else:
                if (
                    confidence < 0.76
                    or margin < 0.008
                    or int(best.get("view_votes", 0)) < 2
                    or int(best.get("temporal_votes", samples)) < 2
                    or float(best.get("temporal_average_rank", 0.0)) > 1.0
                    or asserted_counts.get(entity_id, 0) >= 2
                    or (collision and (confidence < 0.86 or margin < 0.025))
                ):
                    continue

            card["match"] = {
                "entity_id": entity_id,
                "entity_kind": str(best["entity_kind"]),
                "name_en": str(best["name_en"]),
                "distance": int(best["distance"]),
                "confidence": confidence,
                "catalog_revision": str(best.get("catalog_revision", revision)),
                "resolution": "temporal_multiview_action_consensus",
                "samples": samples,
                "margin": round(margin, 6),
            }
            asserted_counts[entity_id] = asserted_counts.get(entity_id, 0) + 1
        return result

    def record_action_hand(
        self,
        at_ms: int,
        cards: list[dict[str, Any]],
        frame: np.ndarray | None = None,
        count_observation: dict[str, Any] | None = None,
    ) -> None:
        """Record a stable, private snapshot of the exposed local Action hand."""
        if self.closed or not cards or self.semantic_phase != "action":
            return
        cards = self._reconcile_action_hand(cards, at_ms=at_ms)
        observed_count = len(cards)
        geometry = self._hand_geometry(count_observation)
        gap_is_compatible = (
            self._hand_candidate_at_ms is None or at_ms - self._hand_candidate_at_ms <= 3500
        )
        if (
            observed_count == self._hand_candidate
            and gap_is_compatible
            and self._compatible_hand_geometry(self._hand_candidate_geometry, geometry)
        ):
            self._hand_candidate_count += 1
            self._hand_candidate_observations.append(cards)
            del self._hand_candidate_observations[:-4]
        else:
            self._hand_candidate = observed_count
            self._hand_candidate_count = 1
            self._hand_candidate_observations = [cards]
        self._hand_candidate_at_ms = at_ms
        self._hand_candidate_geometry = geometry
        if self._hand_candidate_count < 2:
            return
        cards = self._aggregate_action_hand_observations()
        cards = self._reconcile_action_hand(cards, at_ms=at_ms)
        cards = self._resolve_new_action_identities(
            cards,
            samples=self._hand_candidate_count,
        )
        fingerprint = self._hand_fingerprint(cards)
        if fingerprint == self._last_hand_snapshot:
            return
        confidence = min(
            (float(item.get("match", {}).get("confidence", 0.55)) for item in cards),
            default=0.55,
        )
        current_count = int(self.writer.state["players"][self.observer_id]["hand_count"])
        current_visible = self.writer.state["players"][self.observer_id].get("visible_hand", [])
        known_before_ids = Counter(
            str(card["match"]["entity_id"])
            for card in current_visible
            if isinstance(card, dict) and card.get("match", {}).get("entity_id")
        )
        known_after_ids = Counter(
            str(card["match"]["entity_id"])
            for card in cards
            if isinstance(card, dict) and card.get("match", {}).get("entity_id")
        )
        known_before = sum(known_before_ids.values())
        known_after = sum(known_after_ids.values())
        count_confidence = float((count_observation or {}).get("confidence", confidence))
        delta = observed_count - current_count
        allowed_identity_losses = max(0, -delta)
        missing_known_identities = known_before_ids - known_after_ids
        identity_transition_is_credible = (
            sum(missing_known_identities.values()) <= allowed_identity_losses
        )
        transition_is_credible = (
            delta == 0
            or (0 < delta <= 2 and count_confidence >= 0.875)
            or (delta == -1 and count_confidence >= 0.875)
        )
        if delta > 0 and self.current_battle_round_starts <= 1:
            transition_is_credible = (
                transition_is_credible and self._local_card_action_seen_in_current_battle(at_ms)
            )
        transition_is_credible = transition_is_credible and identity_transition_is_credible
        evidence_cards = cards
        if not transition_is_credible:
            evidence_cards = [
                {key: value for key, value in card.items() if key != "match"} for card in cards
            ]
        self.record_proof_frame(at_ms, frame)
        evidence = self.writer.observe(
            at_ms=at_ms,
            kind="action_hand",
            value={
                "source": "action_field",
                "cards": evidence_cards,
                "observed_count": observed_count,
                "count_geometry": count_observation,
            },
            confidence=confidence,
            detector="action-hand-top-visual-v1",
        )
        self._journal(
            "observation",
            at_ms,
            {"match_id": self.match_id, "kind": "action_hand", "evidence": evidence},
        )
        if not transition_is_credible:
            self._append(
                at_ms=at_ms,
                kind="observation_unresolved",
                actor=self.observer_id,
                payload={
                    "category": "hand_count_transition",
                    "reason": "implausible_geometry_or_identity_regression",
                    "previous_count": current_count,
                    "observed_count": observed_count,
                    "count_confidence": count_confidence,
                    "known_identities_before": known_before,
                    "known_identities_after": known_after,
                },
                visibility="private",
                confidence=count_confidence,
                evidence=[evidence],
            )
            return
        self._last_hand_snapshot = fingerprint
        if observed_count > current_count:
            self._append(
                at_ms=at_ms,
                kind="cards_drawn",
                actor=self.observer_id,
                payload={
                    "count": observed_count - current_count,
                    "source": "stable_hand_count_increase",
                    "observed_hand_count": observed_count,
                },
                visibility="private",
                confidence=count_confidence,
                evidence=[evidence],
            )
        elif observed_count < current_count:
            self._append(
                at_ms=at_ms,
                kind="observation_unresolved",
                actor=self.observer_id,
                payload={
                    "category": "hand_count_decrease",
                    "reason": "card_removal_action_not_observed",
                    "previous_count": current_count,
                    "observed_count": observed_count,
                },
                visibility="private",
                confidence=count_confidence,
                evidence=[evidence],
            )
        self._append(
            at_ms=at_ms,
            kind="hand_snapshot",
            actor=self.observer_id,
            payload={
                "stage": "action_field",
                "cards": cards,
                "observed_count": observed_count,
            },
            visibility="private",
            confidence=confidence,
            evidence=[evidence],
        )

    @staticmethod
    def _dice_delta(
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

    def record_field_dice(
        self,
        at_ms: int,
        details: dict[str, Any],
        frame: np.ndarray | None = None,
    ) -> None:
        """Persist stable field snapshots and emit a semantic event on change."""
        if self.closed:
            return
        faces = tuple(str(face) for face in details.get("faces", []))
        candidate_is_contiguous = (
            self._field_dice_candidate_at_ms is not None
            and at_ms - self._field_dice_candidate_at_ms <= self._field_dice_max_gap_ms
        )
        if faces == self._field_dice_candidate and candidate_is_contiguous:
            self._field_dice_candidate_count += 1
        else:
            self._field_dice_candidate = faces
            self._field_dice_candidate_count = 1
        self._field_dice_candidate_at_ms = at_ms
        required_samples = 8 if not faces else 4
        if self._field_dice_candidate_count < required_samples:
            return
        if at_ms - self._last_field_observation_ms < 1000:
            return

        self._last_field_observation_ms = at_ms
        confidences = [float(value) for value in details.get("face_confidences", [])]
        confidence = min(confidences, default=0.72)
        observation_value = {
            "source": "action_field",
            "faces": list(faces),
            "counts": details.get("counts", {}),
            "total": len(faces),
            "slot_measurements": details.get("slot_measurements", []),
        }
        evidence = self.writer.observe(
            at_ms=at_ms,
            kind="field_dice_pool",
            value=observation_value,
            confidence=confidence,
            detector="field-dice-hsv-v1",
            region=details.get("region"),
        )
        self._journal(
            "observation",
            at_ms,
            {"match_id": self.match_id, "kind": "field_dice_pool", "evidence": evidence},
        )
        if faces == self._last_field_dice:
            return
        if self._last_field_dice is not None and sorted(faces) == sorted(self._last_field_dice):
            return

        self.record_proof_frame(at_ms, frame)
        previous = self._last_field_dice
        self._last_field_dice = faces
        self._append(
            at_ms=at_ms,
            kind="dice_pool_observed",
            actor=self.observer_id,
            payload={
                "source": "action_field",
                "faces": list(faces),
                "counts": details.get("counts", {}),
                "total": len(faces),
                "previous_total": len(previous or ()),
                "delta": self._dice_delta(previous, faces),
                "round": self.round_number,
                "battle_index": self.current_battle_index,
            },
            visibility="private",
            evidence=[evidence],
            confidence=confidence,
        )

    def _journal(self, record: str, at_ms: int, value: dict[str, Any]) -> None:
        item = {"record": record, "at_ms": at_ms, **value}
        with self.journal_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()

    def _append(self, **values: Any) -> dict[str, Any]:
        event = self.writer.append(**values)
        self._journal("event", int(event["at_ms"]), {"match_id": self.match_id, "event": event})
        return event

    def record_analyzed_frame(self, at_ms: int, frame: np.ndarray) -> None:
        if not self.proof_report or self.closed:
            return
        self._analyzed_frames_digest.update(int(at_ms).to_bytes(8, "big", signed=False))
        self._analyzed_frames_digest.update(frame.tobytes())
        self._analyzed_frame_count += 1

    def record_proof_frame(self, at_ms: int, frame: np.ndarray | None) -> None:
        if not self.proof_report or frame is None or self._proof_temporary is None:
            return
        at_ms = int(at_ms)
        destination = Path(self._proof_temporary.name) / f"{at_ms:010d}ms.jpg"
        save_array_frame(frame, destination, redact=True)
        self._proof_frames[at_ms] = destination

    def record_battle_counter(
        self,
        at_ms: int,
        counter: dict[str, Any],
        frame: np.ndarray | None = None,
    ) -> None:
        if self.closed:
            return
        index, total = int(counter["index"]), int(counter["total"])
        candidate = (index, total)
        if candidate == self._battle_candidate:
            self._battle_candidate_count += 1
        else:
            self._battle_candidate = candidate
            self._battle_candidate_count = 1
        if self._battle_candidate_count < 2:
            return
        if index < self.current_battle_index:
            return
        if index == self.current_battle_index and total == self.current_battle_total:
            return

        self.record_proof_frame(at_ms, frame)

        confidence = float(counter.get("confidence", 0.9))
        method = str(counter.get("method", "tesseract"))
        evidence = self.writer.observe(
            at_ms=at_ms,
            kind="battle_counter",
            value={
                "index": index,
                "total": total,
                "text": counter.get("text"),
                "method": method,
            },
            confidence=confidence,
            detector=f"battle-counter-{method.replace('_', '-')}-v1",
            region=[0.755, 0.018, 0.839, 0.153],
        )
        self._journal(
            "observation",
            at_ms,
            {
                "match_id": self.match_id,
                "kind": "battle_counter",
                "value": candidate,
                "evidence": evidence,
            },
        )
        common = {"evidence": [evidence], "confidence": confidence}
        if index == self.current_battle_index:
            self.current_battle_total = total
            self._append(
                at_ms=at_ms,
                kind="battle_counter_observed",
                payload={"index": index, "total": total, "inferred": False},
                **common,
            )
            return

        self._append(
            at_ms=at_ms,
            kind="battle_ended",
            payload={
                "index": self.current_battle_index,
                "total": total,
                "reason": "counter_advanced",
            },
            **common,
        )
        self.current_battle_index = index
        self.current_battle_total = total
        self.current_battle_round_starts = 0
        self._append(
            at_ms=at_ms,
            kind="battle_started",
            payload={
                "index": index,
                "total": total,
                "inferred": False,
                "entered_during_round": self.round_number,
            },
            **common,
        )
        self._append(
            at_ms=at_ms,
            kind="character_roster_reset",
            actor=self.opponent_id,
            payload={"battle_index": index, "reason": "new_battle"},
            **common,
        )
        opponent_keys = [key for key in self._identified_characters if key[0] == "opponent"]
        for key in opponent_keys:
            self._identified_characters.pop(key, None)
            self._roster_vote_history.pop(key, None)
            self._identified_character_promotion_metadata.pop(key, None)
        self._opponent_slot_visibility_observations = {0: 0, 1: 0, 2: 0}
        self._roster_unresolved_logged = False
        self._last_roster_observation_ms = -10_000

    def _observe_segment(self, segment: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        label = str(segment["label"])
        at_ms = int(segment["at_ms"])
        details = segment.get("details", {})
        self.record_proof_frame(at_ms, segment.get("_proof_frame"))
        evidence = self.writer.observe(
            at_ms=at_ms,
            kind="screen_phase",
            value={
                "label": label,
                "start_ms": int(segment["start_ms"]),
                "end_ms": int(segment["end_ms"]),
                "details": details,
            },
            confidence=float(segment["score"]),
            detector="phase-template-v1",
        )
        self._journal(
            "observation",
            at_ms,
            {
                "match_id": self.match_id,
                "kind": "screen_phase",
                "label": label,
                "evidence": evidence,
            },
        )
        return evidence, {"evidence": [evidence], "confidence": float(segment["score"])}

    def _flush_starting_hand(self) -> None:
        segment = self.pending_starting_hand
        if segment is None:
            return
        self.pending_starting_hand = None
        details = segment.get("details", {})
        evidence, common = self._observe_segment(segment)
        self._append(
            at_ms=int(segment["start_ms"]),
            kind="phase_changed",
            payload={"phase": "mulligan"},
            **common,
        )
        self._append(
            at_ms=int(segment["at_ms"]),
            kind="mulligan_selected",
            actor=self.observer_id,
            payload={
                "positions": details.get("selected_positions", []),
                "initial_cards": details.get("card_fingerprints", []),
            },
            visibility="private",
            evidence=[evidence],
            confidence=float(segment["score"]),
        )
        initial_cards = list(details.get("initial_hand_cards", []))
        final_cards = list(details.get("final_hand_cards", []))
        hand_cards = list(details.get("hand_cards", []))
        snapshots: list[tuple[str, int, list[dict[str, Any]], np.ndarray | None]]
        if initial_cards or final_cards:
            snapshots = []
            if initial_cards:
                snapshots.append(
                    (
                        "initial_hand",
                        int(details.get("initial_hand_at_ms", segment["at_ms"])),
                        initial_cards,
                        segment.get("_initial_hand_proof_frame"),
                    )
                )
            if final_cards:
                snapshots.append(
                    (
                        "final_starting_hand",
                        int(details.get("final_hand_at_ms", segment["at_ms"])),
                        final_cards,
                        segment.get("_final_hand_proof_frame"),
                    )
                )
        elif hand_cards:
            snapshots = [
                (
                    "starting_hand",
                    int(segment["at_ms"]),
                    hand_cards,
                    segment.get("_proof_frame"),
                )
            ]
        else:
            snapshots = []
        for stage, at_ms, cards, proof_frame in snapshots:
            self.record_proof_frame(at_ms, proof_frame)
            hand_evidence = self.writer.observe(
                at_ms=at_ms,
                kind="starting_hand_cards",
                value={"stage": stage, "cards": cards},
                confidence=float(segment["score"]),
                detector="starting-hand-visual-v2",
            )
            self._journal(
                "observation",
                at_ms,
                {
                    "match_id": self.match_id,
                    "kind": "starting_hand_cards",
                    "evidence": hand_evidence,
                },
            )
            self._append(
                at_ms=at_ms,
                kind="hand_snapshot",
                actor=self.observer_id,
                payload={
                    "stage": stage,
                    "cards": cards,
                    "selected_for_mulligan": details.get("selected_positions", []),
                },
                visibility="private",
                evidence=[hand_evidence],
                confidence=float(segment["score"]),
            )

    def _flush_round_reroll(self) -> None:
        segment = self.pending_round_reroll
        if segment is None:
            return
        self.pending_round_reroll = None
        details = segment.get("details", {})
        evidence, common = self._observe_segment(segment)
        if self.current_battle_round_starts > 0:
            for actor in (self.observer_id, self.opponent_id):
                deck_count = int(self.writer.state["players"][actor]["deck_count"])
                draw_count = min(2, max(0, deck_count))
                if draw_count:
                    self._append(
                        at_ms=int(segment["start_ms"]),
                        kind="cards_drawn",
                        actor=actor,
                        payload={
                            "count": draw_count,
                            "source": "round_start_rule",
                            "identities_visible": actor == self.observer_id,
                        },
                        visibility="private" if actor == self.observer_id else "public",
                        evidence=[evidence],
                        confidence=float(segment["score"]),
                    )
        self.current_battle_round_starts += 1
        self._append(
            at_ms=int(segment["start_ms"]),
            kind="round_started",
            payload={
                "round": self.round_number,
                "phase": "roll",
                "battle_index": self.current_battle_index,
                "round_started_in_battle": self.current_battle_round_starts,
            },
            **common,
        )
        confidences = details.get("face_confidences", [])
        faces = details.get("faces", [])
        self._append(
            at_ms=int(segment["start_ms"]),
            kind="dice_rolled",
            actor=self.observer_id,
            payload={
                "source": "roll_screen",
                "stage": "before_reroll",
                "faces": faces,
                "counts": details.get("counts", {}),
                "total": len(faces),
                "face_confidences": confidences,
                "face_measurements": details.get("face_measurements", []),
            },
            visibility="private",
            evidence=[evidence],
            confidence=min(confidences, default=float(segment["score"])),
        )
        positions = details.get("selected_positions", [])
        selected_faces = [faces[index] for index in positions if index < len(faces)]
        self._append(
            at_ms=int(segment["at_ms"]),
            kind="dice_reroll_selected",
            actor=self.observer_id,
            payload={
                "positions": positions,
                "faces": selected_faces,
                "before_faces": faces,
                "kept_faces": [face for index, face in enumerate(faces) if index not in positions],
                "selected_counts": self._count_faces(selected_faces),
                "context": "round_start",
                "source": "reroll_screen",
            },
            visibility="private",
            **common,
        )

    def _record_action_reroll(self, segment: dict[str, Any]) -> None:
        details = segment.get("details", {})
        evidence, common = self._observe_segment(segment)
        faces = details.get("faces", [])
        positions = details.get("selected_positions", [])
        selected_faces = [faces[index] for index in positions if index < len(faces)]
        self._append(
            at_ms=int(segment["at_ms"]),
            kind="dice_reroll_selected",
            actor=self.observer_id,
            payload={
                "positions": positions,
                "faces": selected_faces,
                "before_faces": faces,
                "kept_faces": [face for index, face in enumerate(faces) if index not in positions],
                "selected_counts": self._count_faces(selected_faces),
                "context": "action_effect",
                "source": "reroll_screen",
            },
            visibility="private",
            evidence=[evidence],
            confidence=common["confidence"],
        )

    def _infer_localized_end_before_roll(self, segment: dict[str, Any]) -> bool:
        banner = self.pending_localized_phase_banner
        self.pending_localized_phase_banner = None
        if banner is None or self.semantic_phase != "action":
            return False
        gap_ms = int(segment["start_ms"]) - int(banner["end_ms"])
        if not 0 <= gap_ms <= 6500:
            return False
        self._append(
            at_ms=int(segment["start_ms"]),
            kind="phase_changed",
            payload={
                "phase": "end",
                "inferred": True,
                "source": "localized_banner_before_roll_screen",
                "banner_at_ms": int(banner["at_ms"]),
            },
            evidence=[str(banner["_evidence"])],
            confidence=float(banner["score"]),
        )
        self.semantic_phase = "end"
        return True

    def _recent_localized_banner_precedes(self, segment: dict[str, Any]) -> bool:
        banner = self.pending_localized_phase_banner
        if banner is None or self.semantic_phase != "action":
            return False
        gap_ms = int(segment["start_ms"]) - int(banner["end_ms"])
        return 0 <= gap_ms <= 6500

    def record_segment(self, segment: dict[str, Any]) -> None:
        if self.closed:
            return
        label = str(segment["label"])
        details = segment.get("details", {})
        at_ms = int(segment["at_ms"])
        self.last_at_ms = max(self.last_at_ms, at_ms)
        if label == "starting_hand":
            self.pending_starting_hand = _merge_same_phase(self.pending_starting_hand, segment)
            return

        self._flush_starting_hand()

        if label == "localized_phase_banner":
            evidence, common = self._observe_segment(segment)
            if self.semantic_phase == "post_roll":
                self._append(
                    at_ms=at_ms,
                    kind="phase_changed",
                    payload={"phase": "action", "localized": True},
                    **common,
                )
                self.semantic_phase = "action"
                self.pending_localized_phase_banner = None
            elif self.semantic_phase == "action":
                self.pending_localized_phase_banner = {**segment, "_evidence": evidence}
            else:
                # Setup/roll/end banners can share this geometry. The roll
                # screen is the unambiguous owner of those state transitions.
                self.pending_localized_phase_banner = None
            return

        if label == "reroll":
            self._infer_localized_end_before_roll(segment)
            if self.semantic_phase in {"setup", "end"}:
                self.round_number += 1
                self.semantic_phase = "roll"
                self.pending_round_reroll = _merge_same_phase(self.pending_round_reroll, segment)
            elif self.semantic_phase == "roll":
                self.pending_round_reroll = _merge_same_phase(self.pending_round_reroll, segment)
            else:
                # Cards and other action effects can open the same Reroll UI.
                # They change dice but do not start a new round.
                self._record_action_reroll(segment)
            return

        if label == "roll_result":
            if self._recent_localized_banner_precedes(segment):
                # A single transition frame can resemble the result screen
                # before the actual reroll segment. Keep the banner pending so
                # that validated reroll geometry owns the round boundary.
                self._observe_segment(segment)
                return
            if self.semantic_phase == "post_roll":
                # The result animation can disappear and reappear before the
                # action banner. It is still the same round-start dice pool.
                self._observe_segment(segment)
                return
            was_round_roll = self.semantic_phase == "roll"
            self._flush_round_reroll()
            evidence, common = self._observe_segment(segment)
            confidences = details.get("face_confidences", [])
            self._append(
                at_ms=at_ms,
                kind="dice_pool_set",
                actor=self.observer_id,
                payload={
                    "source": "roll_result_screen",
                    "stage": "after_reroll",
                    "faces": details.get("faces", []),
                    "counts": details.get("counts", {}),
                    "total": len(details.get("faces", [])),
                    "face_confidences": confidences,
                    "face_measurements": details.get("face_measurements", []),
                    "context": "round_start" if was_round_roll else "action_effect",
                },
                visibility="private",
                evidence=[evidence],
                confidence=min(confidences, default=float(segment["score"])),
            )
            if was_round_roll:
                self.semantic_phase = "post_roll"
        elif label == "action_phase":
            self.pending_localized_phase_banner = None
            self._flush_round_reroll()
            evidence, common = self._observe_segment(segment)
            if self.semantic_phase != "action":
                self._append(
                    at_ms=at_ms, kind="phase_changed", payload={"phase": "action"}, **common
                )
            self.semantic_phase = "action"
        elif label == "end_phase":
            self.pending_localized_phase_banner = None
            self._flush_round_reroll()
            evidence, common = self._observe_segment(segment)
            if self.semantic_phase != "end":
                self._append(
                    at_ms=int(segment["start_ms"]),
                    kind="phase_changed",
                    payload={"phase": "end"},
                    **common,
                )
            self.semantic_phase = "end"
        else:
            self._observe_segment(segment)

    @staticmethod
    def _count_faces(faces: list[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for face in faces:
            counts[face] = counts.get(face, 0) + 1
        return dict(sorted(counts.items()))

    def flush_pending(self) -> None:
        self._flush_starting_hand()
        self._flush_round_reroll()

    def end(self, boundary: BoundaryEvent, *, victory: bool = False) -> Path:
        if self.closed:
            raise RuntimeError("Match recorder is already closed")
        self.flush_pending()
        if self.current_battle_total is None:
            self.current_battle_total = 1
            self._append(
                at_ms=boundary.at_ms,
                kind="battle_counter_observed",
                payload={"index": self.current_battle_index, "total": 1, "inferred": True},
                confidence=0.6,
            )
        self._append(
            at_ms=boundary.at_ms,
            kind="battle_ended",
            payload={
                "index": self.current_battle_index,
                "total": self.current_battle_total,
                "reason": "match_ended",
            },
        )
        self.closed = True
        payload: dict[str, Any] = {
            "reason": boundary.reason,
            "field_absent_since_ms": boundary.observed_since_ms
            if boundary.reason == "tcg_field_absent"
            else None,
        }
        if victory:
            payload.update({"winner": self.observer_id, "result": "victory"})
        self._append(at_ms=boundary.at_ms, kind="match_ended", payload=payload)
        bundle = self.writer.bundle()
        verification = verify_bundle(bundle)
        if not verification["valid"]:
            raise RuntimeError(
                "Generated stream log failed verification: " + "; ".join(verification["errors"])
            )
        destination = self.output_directory / f"{self.match_id}.gil.json"
        atomic_write_bytes(
            destination, (json.dumps(bundle, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        )
        self._journal(
            "match_saved",
            boundary.at_ms,
            {"match_id": self.match_id, "path": destination.name, "seal": bundle["seal"]},
        )
        if self.proof_report:
            self.proof_path = self.output_directory / f"{self.match_id}.proof"
            source_sha256: str | None = None
            if self._proof_source_path is not None and self._proof_source_stat is not None:
                current_stat = self._proof_source_path.stat()
                if (
                    current_stat.st_size == self._proof_source_stat.st_size
                    and current_stat.st_mtime_ns == self._proof_source_stat.st_mtime_ns
                ):
                    source_sha256 = file_sha256(self._proof_source_path)
            build_live_proof_package(
                destination,
                self._proof_frames,
                self.proof_path,
                source_name=str(self.writer.header.get("source", {}).get("uri", "live-source")),
                source_sha256=source_sha256,
                analyzed_frames_sha256=self._analyzed_frames_digest.hexdigest(),
                analyzed_frame_count=self._analyzed_frame_count,
                redacted=True,
            )
            if self._proof_temporary is not None:
                temporary_path = Path(self._proof_temporary.name).resolve()
                self._proof_frames.clear()
                self._proof_temporary.cleanup()
                if temporary_path.exists():
                    shutil.rmtree(temporary_path)
                if temporary_path.exists():
                    raise RuntimeError(f"Temporary proof frames were not removed: {temporary_path}")
        return destination


def run_stream_logger(
    source: str,
    output_directory: Path,
    *,
    observer_id: str = "player",
    opponent_id: str = "opponent",
    fps: float = 4.0,
    realtime: bool = False,
    boundary_config: BoundaryConfig | None = None,
    catalog: CardCatalog | None = None,
    proof_reports: bool = True,
    match_id: str | None = None,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    if match_id is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}", match_id):
        raise ValueError(
            "match_id must be 1-120 filesystem-safe ASCII characters "
            "(letters, digits, dot, underscore, or hyphen)"
        )
    output_directory.mkdir(parents=True, exist_ok=True)
    session_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    journal_path = output_directory / f"{session_id}.ndjson"
    analyzer = StreamFrameAnalyzer(catalog)
    boundary_detector = MatchBoundaryDetector(boundary_config)
    segmenter = PhaseSegmenter()
    card_segmenter = CardPresentationSegmenter()
    tuning_segmenter = ElementalTuningSegmenter()
    banner_episodes = BannerEpisodes()
    recorder: MatchRecorder | None = None
    match_number = 0
    saved: list[Path] = []
    proof_paths: list[Path] = []
    last_at_ms = 0
    last_frame: np.ndarray | None = None
    analyzed_frame_count = 0

    def save_end(
        boundary: BoundaryEvent,
        *,
        victory: bool = False,
        proof_frame: np.ndarray | None = None,
    ) -> None:
        nonlocal recorder, segmenter, card_segmenter, tuning_segmenter, banner_episodes
        if recorder is None:
            return
        recorder.record_proof_frame(boundary.at_ms, proof_frame)
        for segment in segmenter.flush():
            recorder.record_segment(segment)
        for card_segment in card_segmenter.flush():
            recorder.record_card_presentation(card_segment)
        for tuning_segment in tuning_segmenter.flush():
            recorder.record_elemental_tuning(tuning_segment)
        saved.append(recorder.end(boundary, victory=victory))
        if recorder.proof_path is not None:
            proof_paths.append(recorder.proof_path)
        recorder = None
        segmenter = PhaseSegmenter()
        card_segmenter = CardPresentationSegmenter()
        tuning_segmenter = ElementalTuningSegmenter()
        banner_episodes = BannerEpisodes()
        analyzer.reset_geometry()

    frames = iter_stream_frames(source, fps=fps, realtime=realtime)
    try:
        for at_ms, frame in frames:
            analyzed_frame_count += 1
            last_at_ms = at_ms
            last_frame = frame
            if recorder is not None:
                analyzer.expected_hand_count = max(
                    0,
                    int(recorder.writer.state["players"][observer_id]["hand_count"]),
                )
            analysis = analyzer.analyze(at_ms, frame)
            if recorder is not None:
                recorder.record_analyzed_frame(at_ms, frame)
            for segment in segmenter.push(analysis, frame if proof_reports else None):
                if recorder is not None:
                    recorder.record_segment(segment)
            if recorder is not None:
                banner = banner_episodes.push(at_ms, analysis.action_banner or {})
                if banner is not None:
                    recorder.record_action_banner(banner)
                for card_segment in card_segmenter.push(analysis, frame if proof_reports else None):
                    recorder.record_card_presentation(card_segment)
                for tuning_segment in tuning_segmenter.push(
                    analysis, frame if proof_reports else None
                ):
                    recorder.record_elemental_tuning(tuning_segment)

            explicit_victory = analysis.phase == "victory" and analysis.phase_score >= 0.68
            for boundary in boundary_detector.update(
                at_ms, float(analysis.presence["score"]), explicit_end=explicit_victory
            ):
                if boundary.kind == "match_started":
                    match_number += 1
                    card_segmenter = CardPresentationSegmenter()
                    tuning_segmenter = ElementalTuningSegmenter()
                    banner_episodes = BannerEpisodes()
                    recorder = MatchRecorder(
                        output_directory=output_directory,
                        journal_path=journal_path,
                        session_id=session_id,
                        match_number=match_number,
                        match_id=(
                            match_id
                            if match_id is not None and match_number == 1
                            else f"{match_id}-part-{match_number:04d}"
                            if match_id is not None
                            else None
                        ),
                        observer_id=observer_id,
                        opponent_id=opponent_id,
                        source=source,
                        fps=fps,
                        boundary=boundary,
                        catalog=catalog,
                        battle_counter_available=analyzer.battle_detector.available,
                        proof_report=proof_reports,
                    )
                    recorder.record_analyzed_frame(at_ms, frame)
                    recorder.record_proof_frame(boundary.at_ms, frame)
                elif boundary.kind == "match_ended":
                    save_end(
                        boundary,
                        victory=boundary.reason == "result_screen",
                        proof_frame=frame,
                    )
            if recorder is not None and analysis.battle_counter is not None:
                recorder.record_battle_counter(at_ms, analysis.battle_counter, frame)
            if recorder is not None and analysis.field_dice is not None:
                recorder.record_field_dice(at_ms, analysis.field_dice, frame)
            if recorder is not None and analysis.character_roster is not None:
                recorder.record_character_roster(at_ms, analysis.character_roster, frame)
            if recorder is not None and analysis.action_hand is not None:
                recorder.record_action_hand(
                    at_ms,
                    analysis.action_hand,
                    frame,
                    analysis.action_hand_count,
                )
    except KeyboardInterrupt:
        if recorder is not None:
            save_end(
                BoundaryEvent("match_ended", last_at_ms, "interrupted", last_at_ms),
                proof_frame=last_frame,
            )
    else:
        for boundary in boundary_detector.finish(last_at_ms):
            save_end(boundary, proof_frame=last_frame)
    finally:
        close = getattr(frames, "close", None)
        if close is not None:
            close()

    elapsed_seconds = time.perf_counter() - started_at
    media_seconds = last_at_ms / 1000.0
    summary = {
        "session_id": session_id,
        "source": _safe_source_label(source),
        "analysis_fps": fps,
        "analyzed_frame_count": analyzed_frame_count,
        "media_seconds": round(media_seconds, 3),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "effective_processing_fps": round(
            analyzed_frame_count / elapsed_seconds if elapsed_seconds else 0.0,
            3,
        ),
        "processing_realtime_factor": round(
            media_seconds / elapsed_seconds if elapsed_seconds else 0.0,
            3,
        ),
        "peak_rss_bytes": _peak_rss_bytes(),
        "catalog": catalog.summary() if catalog is not None else None,
        "journal": str(journal_path),
        "matches": [str(path) for path in saved],
        "proof_reports": [str(path / "report.html") for path in proof_paths],
    }
    summary_path = output_directory / f"{session_id}.summary.json"
    atomic_write_bytes(
        summary_path, (json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    )
    summary["summary"] = str(summary_path)
    return summary
