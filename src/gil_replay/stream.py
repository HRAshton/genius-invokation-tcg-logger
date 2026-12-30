from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .action_banners import BannerEpisodes
from .analysis import FrameAnalysis as FrameAnalysis
from .analysis import StreamFrameAnalyzer as StreamFrameAnalyzer
from .atomic_files import atomic_write_bytes
from .boundaries import BoundaryConfig as BoundaryConfig
from .boundaries import BoundaryEvent as BoundaryEvent
from .boundaries import MatchBoundaryDetector as MatchBoundaryDetector
from .capture import _windows_desktop_capture_source as _windows_desktop_capture_source
from .capture import iter_stream_frames as iter_stream_frames
from .catalog import CardCatalog
from .character_item_vision import ItemZone
from .combat_cues import CombatCueSpec
from .observation_pipeline import AuraProfiles
from .observation_profile import ObservationProfile
from .recorder import MatchRecorder as MatchRecorder
from .recorder import _safe_source_label as _safe_source_label
from .segmentation import CardPresentationSegmenter as CardPresentationSegmenter
from .segmentation import ElementalTuningSegmenter as ElementalTuningSegmenter
from .segmentation import PhaseSegmenter as PhaseSegmenter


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
        get_current_process = ctypes.windll.kernel32.GetCurrentProcess  # type: ignore[attr-defined]
        get_process_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo  # type: ignore[attr-defined]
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


def run_stream_logger(
    source: str,
    output_directory: Path,
    *,
    observer_id: str = "player",
    opponent_id: str = "opponent",
    fps: float = 4.0,
    realtime: bool = False,
    inactivity_timeout: float | None = None,
    boundary_config: BoundaryConfig | None = None,
    catalog: CardCatalog | None = None,
    proof_reports: bool = True,
    match_id: str | None = None,
    spatial_log: bool = False,
    item_zones: tuple[ItemZone, ...] = (),
    observation_profile: ObservationProfile | None = None,
    aura_profiles: AuraProfiles | None = None,
    combat_cues: tuple[CombatCueSpec, ...] = (),
    trace_level: str = "normal",
) -> dict[str, Any]:
    started_at = time.perf_counter()
    if trace_level not in {"normal", "detailed", "debug"}:
        raise ValueError("Unknown trace level")
    if match_id is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}", match_id):
        raise ValueError(
            "match_id must be 1-120 filesystem-safe ASCII characters "
            "(letters, digits, dot, underscore, or hyphen)"
        )
    output_directory.mkdir(parents=True, exist_ok=True)
    session_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    journal_path = output_directory / f"{session_id}.ndjson"
    from .spatial import SpatialLog
    geometry_path = output_directory / f"{session_id}.spatial.ndjson" if spatial_log else None
    geometry = SpatialLog(geometry_path) if geometry_path is not None else None
    analyzer = StreamFrameAnalyzer(catalog, spatial=spatial_log, item_zones=item_zones,
                                   observation_profile=observation_profile,
                                   aura_profiles=aura_profiles, combat_cues=combat_cues)
    boundary_detector = MatchBoundaryDetector(boundary_config)
    segmenter = PhaseSegmenter()
    card_segmenter = CardPresentationSegmenter()
    tuning_segmenter = ElementalTuningSegmenter()
    banner_episodes = BannerEpisodes()
    recorder: MatchRecorder | None = None
    match_number = 0
    saved: list[Path] = []
    proof_paths: list[Path] = []
    proof_failures: list[dict[str, str]] = []
    trace_paths: list[Path] = []
    last_at_ms = 0
    last_frame: np.ndarray | None = None
    analyzed_frame_count = 0
    termination = "eof"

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
        if recorder.trace_path is not None:
            trace_paths.append(recorder.trace_path)
        if geometry is not None:
            geometry.sync(recorder.match_id, recorder.writer)
        if recorder.proof_path is not None:
            proof_paths.append(recorder.proof_path)
        if recorder.proof_error is not None:
            proof_failures.append({"match_id": recorder.match_id, "error": recorder.proof_error})
        recorder = None
        segmenter = PhaseSegmenter()
        card_segmenter = CardPresentationSegmenter()
        tuning_segmenter = ElementalTuningSegmenter()
        banner_episodes = BannerEpisodes()
        analyzer.reset_geometry()

    frames = iter_stream_frames(source, fps=fps, realtime=realtime,
                                inactivity_timeout=inactivity_timeout)
    try:
        for at_ms, frame in frames:
            analyzed_frame_count += 1
            last_at_ms = at_ms
            last_frame = frame
            if recorder is not None:
                count = recorder.writer.state["players"][observer_id]["hand_count"]
                # Geometry detection must never turn an unknown count into zero.
                analyzer.expected_hand_count = count
                analyzer.character_energy_capacities = recorder.character_energy_capacities()
                analyzer.opponent_energy_capacities = recorder.character_energy_capacities("opponent")
                analyzer.variable_opponent_layout = recorder.variable_opponent_layout
            analysis = analyzer.analyze(at_ms, frame)
            if geometry is not None and analysis.spatial is not None:
                geometry.frame(at_ms, analysis.spatial)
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
                        trace_level=trace_level,
                    )
                    recorder.record_analyzed_frame(at_ms, frame)
                    recorder.record_proof_frame(boundary.at_ms, frame)
                elif boundary.kind == "match_ended":
                    save_end(
                        boundary,
                        victory=boundary.reason == "result_screen",
                        proof_frame=frame,
                    )
            if recorder is not None:
                recorder.trace_frame(analysis)
            battle_advanced = False
            if recorder is not None and analysis.battle_counter is not None:
                old_battle = recorder.current_battle_index
                recorder.record_battle_counter(at_ms, analysis.battle_counter, frame)
                battle_advanced = recorder.current_battle_index != old_battle
            if recorder is not None and analysis.field_dice is not None:
                recorder.record_field_dice(at_ms, analysis.field_dice, frame)
            if recorder is not None:
                row = None if battle_advanced else analysis.opponent_row
                recorder.record_opponent_row(at_ms, row, frame)
                facts = analysis.character_state
                if battle_advanced or recorder.variable_opponent_layout or row is not None:
                    facts = tuple(fact for fact in facts if fact.side == "player")
                recorder.record_character_state(at_ms, facts, frame)
                recorder.record_extended(at_ms, analysis.extended, frame,
                                         exclude_opponent_characters=battle_advanced)
            if recorder is not None and analysis.character_roster is not None:
                roster = analysis.character_roster
                if (
                    battle_advanced or recorder.variable_opponent_layout
                    or analysis.opponent_row is not None
                ):
                    roster = [item for item in roster if item.get("actor_side") != "opponent"]
                if roster:
                    recorder.record_character_roster(at_ms, roster, frame)
            if recorder is not None and analysis.action_hand is not None:
                recorder.record_action_hand(
                    at_ms,
                    analysis.action_hand,
                    frame,
                    analysis.action_hand_count,
                )
            if geometry is not None and recorder is not None:
                geometry.sync(recorder.match_id, recorder.writer)
    except KeyboardInterrupt:
        termination = "interrupted"
        if recorder is not None:
            save_end(
                BoundaryEvent("match_ended", last_at_ms, "interrupted", last_at_ms),
                proof_frame=last_frame,
            )
    else:
        for boundary in boundary_detector.finish(last_at_ms):
            save_end(boundary, proof_frame=last_frame)
    finally:
        try:
            close = getattr(frames, "close", None)
            if close is not None:
                close()
        finally:
            if recorder is not None:
                recorder.discard_proof_frames()
                recorder.close_trace_stream()
            if geometry is not None:
                geometry.close()

    elapsed_seconds = time.perf_counter() - started_at
    media_seconds = last_at_ms / 1000.0
    summary = {
        "session_id": session_id,
        "spatial_log": str(geometry_path) if geometry_path is not None else None,
        "termination": termination,
        "replay_schema_version": 4,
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
        "proof_failures": proof_failures,
    }
    if trace_level != "normal":
        summary["trace_logs"] = [str(path) for path in trace_paths]
    summary_path = output_directory / f"{session_id}.summary.json"
    atomic_write_bytes(
        summary_path, (json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    )
    summary["summary"] = str(summary_path)
    return summary
