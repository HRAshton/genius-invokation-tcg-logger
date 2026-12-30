"""Match-local evidence, replay state and sealed output recording."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import numpy as np

from .atomic_files import atomic_write_bytes
from .boundaries import BoundaryEvent
from .catalog import CardCatalog
from .character_items import CharacterItemTracker
from .character_tracking import CharacterFact, CharacterStateTracker, Side
from .character_vision import character_fact_region
from .combat_cues import CombatCueEpisodes
from .combat_fusion import CombatEvidence, EvidenceFusion, describe_health_change
from .detail_panels import PanelTracker
from .field_tracking import FieldTracker
from .hand_identity import (
    aggregate_action_hand_observations,
    reconcile_action_hand,
    resolve_new_action_identities,
)
from .ledger import LedgerWriter, verify_bundle
from .media import save_array_frame
from .observation_pipeline import ExtendedFrame
from .observation_trace import TraceWriter
from .opponent_row import OPPONENT_ROW_REGION, OpponentRow, OpponentRowTracker, PortraitTrackBinder
from .proof import build_live_proof_package, file_sha256
from .trackers import BattleCounterTracker, FieldDiceTracker, HandSampleTracker, dice_delta


def _players(observer_id: str, opponent_id: str) -> list[dict[str, Any]]:
    # Slot identifiers are reference positions, not confirmed characters.
    return [
        {"id": player_id, "characters": [
            {"id": f"{player_id}.character_{index}"} for index in range(1, 4)
        ]}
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
        trace_level: str = "normal",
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
        self._battle_counter = BattleCounterTracker()
        self._character_state = CharacterStateTracker(max_gap_ms=max(750, round(2000 / fps)))
        gap = max(750, round(2000 / fps))
        self._items = CharacterItemTracker(gap)
        self._field = FieldTracker(gap)
        self._panels = PanelTracker(gap)
        self._combat_context = EvidenceFusion()
        self._combat_cues = CombatCueEpisodes(max_gap_ms=gap, release_ms=max(750, 2 * gap))
        self._opponent_row = OpponentRowTracker(max_gap_ms=max(750, round(2000 / fps)))
        self._portrait_tracks = PortraitTrackBinder(max_gap_ms=max(750, round(2000 / fps)))
        self.variable_opponent_layout = False
        self._positive_auras_seen: dict[tuple[str, int], set[str]] = {}
        self._field_dice = FieldDiceTracker(max_gap_ms=max(750, round(2000 / fps)))
        self._last_roster_observation_ms = -10_000
        self._identified_characters: dict[tuple[str, int], str] = {}
        self._roster_vote_history: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self._identified_character_promotion_metadata: dict[tuple[str, int], dict[str, float]] = {}
        self._opponent_slot_visibility_observations: dict[int, int] = {0: 0, 1: 0, 2: 0}
        self._roster_unresolved_logged = False
        self._last_primary_card_ms: dict[str, int] = {}
        self._last_primary_card_identity: dict[str, str] = {}
        self._last_tuning_ms = -10_000
        self._hand_samples = HandSampleTracker()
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
        self.proof_error: str | None = None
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
            "debounced HP and active slots on calibrated three-slot phone action fields",
            "unbound visible one-, two- and four-card opponent rows",
            "catalog-bound three-slot energy and positive-only elemental icon observations",
        ]
        unavailable_coverage = [
            "card play without a confirmed visual identity",
            "damage and healing",
            "HP and energy outside the calibrated action field; complete aura sets",
            "draw and discard",
            "statuses, summons and supports",
        ]
        if battle_counter_available:
            automatic_coverage.append("multi-battle fixed-position numeric glyphs when visible")
        else:
            unavailable_coverage.append("multi-battle numeric counter (tesseract unavailable)")
        self.writer = LedgerWriter(
            {
                "schema_version": 4,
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
                "initial_state_provenance": {
                    "basis": "unknown_until_observed",
                    "character_slots": "reference_positions_not_confirmed_roster",
                    "round_number": "recording_relative",
                    "collections": "observed_entries_not_complete_game_state",
                },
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
        self.trace: TraceWriter | None = None
        self._trace_stream = None
        self._trace_state = None
        self.trace_path: Path | None = None
        self.trace_level = trace_level
        if trace_level not in {"normal", "detailed", "debug"}:
            raise ValueError("Unknown trace level")
        if trace_level != "normal":
            self.trace_path = output_directory / f"{self.match_id}.trace.ndjson"
            self._trace_stream = self.trace_path.open("x", encoding="utf-8")
            self.trace = TraceWriter(self._trace_stream, self.match_id, boundary.at_ms, gap,
                                     side_by_actor={observer_id: "player", opponent_id: "opponent"})
            self._trace_state = deepcopy(self.writer.state)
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
        if self.trace is not None:
            self.trace.roster_vote(key, evidence, top_candidate)

        def trace_decision(outcome: str, reason: str, selected: str | None = None) -> None:
            if self.trace is not None:
                self.trace.roster_decision(at_ms, key, outcome, reason, selected)

        history = self._roster_vote_history.setdefault(key, [])
        history.append(dict(top_candidate))
        del history[:-30]
        recent_history = history[-5:]
        if existing_id is not None:
            incoming_id = str(top_candidate.get("entity_id"))
            if incoming_id == existing_id:
                trace_decision("retained", "same_identity", existing_id)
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
                trace_decision("retained", "replacement_not_supported", existing_id)
                return True
        if len(recent_history) < 3:
            trace_decision("deferred", "insufficient_samples")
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
                trace_decision("deferred", "consensus_not_established")
                return False
            best_id = sustained_best_id
            best_count = sustained_best_count
            average_score = sustained_average_score
            average_confidence = sustained_average_confidence
            names[best_id] = str(sustained[-1]["name_en"])
            promotion_samples = len(history)
        if self._is_duplicate_side_identity(key[0], key[1], best_id):
            trace_decision("rejected", "identity_already_bound_to_other_slot", best_id)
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
        trace_decision("accepted", "temporal_consensus", best_id)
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

    def character_energy_capacities(self, side: Side = "player") -> tuple[int | None, ...]:
        """Resolve pip counts from pinned catalog identities, never a default."""
        if self.catalog is None:
            return (None, None, None)
        actor = self.observer_id if side == "player" else self.opponent_id
        player = self.writer.state["players"][actor]
        capacities: list[int | None] = []
        for slot in range(3):
            character = player["characters"].get(f"{actor}.character_{slot + 1}", {})
            catalog_id = character.get("catalog_id")
            entity = self.catalog.characters.get(catalog_id, {}) if isinstance(catalog_id, str) else {}
            capacity = entity.get("max_energy")
            capacities.append(capacity if type(capacity) is int and 1 <= capacity <= 3 else None)
        return tuple(capacities)

    def _extended_evidence(
        self, at_ms: int, kind: str, value: dict[str, Any], frame: np.ndarray | None,
    ) -> str:
        if at_ms not in self._proof_frames:
            self.record_proof_frame(at_ms, frame)
        evidence = self.writer.observe(at_ms=at_ms, kind=kind, value=value, confidence=0.8,
                                       detector=f"{kind}-two-sample-v1")
        self._journal("observation", at_ms, {"match_id": self.match_id, "kind": kind,
                                             "evidence": evidence})
        return evidence

    def record_extended(
        self, at_ms: int, observation: ExtendedFrame, frame: np.ndarray | None = None,
        *, exclude_opponent_characters: bool = False,
    ) -> None:
        if self.closed:
            return
        items = observation.items
        if exclude_opponent_characters or self.variable_opponent_layout:
            items = tuple(item for item in items if item.side == "player")
        item_changes = self._items.push(at_ms, items)
        if self.trace is not None:
            changed_items = {change.after.location for change in item_changes}
            for item in items:
                trace_source = f"item:{item.side}:{item.slot}:{item.kind}:{item.key}"
                self.trace.tracker_decision(at_ms, trace_source, asdict(item),
                                            "updated" if item.location in changed_items
                                            else "unchanged_or_unconfirmed")
        for change in item_changes:
            item = change.after
            actor = self.observer_id if item.side == "player" else self.opponent_id
            if item.slot is None:
                continue
            character_id = f"{actor}.character_{item.slot + 1}"
            if character_id not in self.writer.state["players"][actor]["characters"]:
                continue
            evidence = self._extended_evidence(at_ms, "character_item", asdict(item), frame)
            self._append(at_ms=at_ms, kind="character_status_set", actor=actor,
                         payload=change.replay_payload(actor, character_id),
                         confidence=0.8, evidence=[evidence])
            if item.present and (item.shield is not None or item.uses is not None):
                self._combat_context.remember(CombatEvidence(
                    evidence, at_ms, "shield" if item.shield is not None else "charges",
                    (actor, character_id),
                ))
        field_changes = self._field.push(at_ms, observation.field)
        if self.trace is not None:
            changed_slots = {update.key for update in field_changes}
            for fact in observation.field:
                key = fact.key
                self.trace.tracker_decision(at_ms, f"field:{key.side}:{key.kind}:{key.slot}",
                                            asdict(fact), "updated" if key in changed_slots
                                            else "unchanged_or_unconfirmed")
        for update in field_changes:
            field_item = update.after
            actor = self.observer_id if field_item.key.side == "player" else self.opponent_id
            event_kind = {"support": "support_set", "summon": "summon_set",
                          "combat_status": "combat_status_set"}[field_item.key.kind]
            evidence = self._extended_evidence(at_ms, "field_object", asdict(update), frame)
            payload: dict[str, Any] = {"player_id": actor,
                                       "id": f"field:{field_item.key.kind}:{field_item.key.slot}"}
            if field_item.present is False:
                payload["removed"] = True
            else:
                payload["value"] = {"card_id": field_item.card_id, "uses": field_item.uses,
                                    "visual_key": field_item.visual_key, "slot": field_item.key.slot}
            self._append(at_ms=at_ms, kind=event_kind, actor=actor, payload=payload,
                         confidence=0.8, evidence=[evidence])
        panel_observation = observation.panel
        if (panel_observation and panel_observation.target
                and panel_observation.target.kind == "character"
                and panel_observation.target.side == "opponent"
                and (exclude_opponent_characters or self.variable_opponent_layout)):
            panel_observation = replace(panel_observation, target=None)
        panel = self._panels.push(at_ms, panel_observation)
        if self.trace is not None and panel_observation is not None:
            self.trace.tracker_decision(at_ms, "panel", asdict(panel_observation),
                                        "confirmed" if panel is not None else "unchanged_or_unconfirmed")
        if panel is not None:
            evidence = self._extended_evidence(at_ms, "detail_panel", asdict(panel), frame)
            if panel.target and panel.target.kind == "character" and 0 <= panel.target.slot < 3:
                actor = self.observer_id if panel.target.side == "player" else self.opponent_id
                self._combat_context.remember(CombatEvidence(
                    evidence, at_ms, "panel", (actor, f"{actor}.character_{panel.target.slot + 1}"),
                ))
        cues = observation.cues
        if exclude_opponent_characters or self.variable_opponent_layout:
            cues = tuple(replace(cue,
                                 target=None if cue.target and cue.target[0] == "opponent" else cue.target,
                                 source=None if cue.source and cue.source[0] == "opponent" else cue.source)
                         for cue in cues)
        episodes = self._combat_cues.push(at_ms, cues)
        if self.trace is not None:
            emitted = {episode.observation.id for episode in episodes}
            for cue in cues:
                self.trace.tracker_decision(at_ms, f"cue:{cue.id}", asdict(cue),
                                            "confirmed" if cue.id in emitted else "unchanged_or_unconfirmed")
        for episode in episodes:
            cue = episode.observation
            def binding(value: tuple[Side, int] | None) -> dict[str, str] | None:
                if value is None:
                    return None
                actor = self.observer_id if value[0] == "player" else self.opponent_id
                return {"player_id": actor, "character_id": f"{actor}.character_{value[1] + 1}"}

            target, source = binding(cue.target), binding(cue.source)
            value = {"cue_id": cue.id, "kind": cue.kind, "value": cue.value,
                     "box": list(cue.box), "since_ms": episode.since_ms,
                     "target": target, "source": source, "cause": None}
            evidence = self._extended_evidence(at_ms, "combat_cue", value, frame)
            # Cue numbers and HP transitions are independent observations.
            # Applying a damage/healing delta here would count it twice.
            self._append(at_ms=at_ms, kind="observation_unresolved", confidence=cue.confidence,
                         payload={"category": "combat_cue", "reason": "visual_indicator_only",
                                  **value}, evidence=[evidence])
            if target:
                self._combat_context.remember(CombatEvidence(
                    evidence, at_ms, cue.kind, (target["player_id"], target["character_id"]),
                ))

    def record_character_state(
        self, at_ms: int, facts: tuple[CharacterFact, ...], frame: np.ndarray | None = None
    ) -> None:
        if self.closed:
            return
        if self.variable_opponent_layout:
            facts = tuple(fact for fact in facts if fact.side == "player")
        previous_at_ms = self._character_state.previous_at_ms
        confirmed = self._character_state.push(at_ms, facts)
        if self.trace is not None:
            confirmed_set = set(confirmed)
            for fact in facts:
                suffix = f":{fact.value}" if fact.field == "aura" else ""
                source = f"character:{fact.side}:{fact.slot}:{fact.field}{suffix}"
                self.trace.tracker_decision(at_ms, source, asdict(fact),
                                            "confirmed" if fact in confirmed_set
                                            else "not_confirmed_by_tracker")
        proof_saved = False
        for fact in confirmed:
            actor = self.observer_id if fact.side == "player" else self.opponent_id
            player = self.writer.state["players"][actor]
            character_id = f"{actor}.character_{fact.slot + 1}"
            character = player["characters"].get(character_id)
            if character is None:
                continue
            payload: dict[str, Any]
            recovery = (
                fact.field == "hp" and character["hp"] == 0
                and isinstance(fact.value, int) and fact.value > 0
            )
            if fact.field == "aura_set":
                if not isinstance(fact.value, tuple) or character["defeated"] is True:
                    continue
                # The typed complete-set input is distinct from a positive
                # icon or a missing sample. No current phone detector claims
                # completeness without calibrated full-strip evidence.
                auras = list(fact.value)
                aura_key = (fact.side, fact.slot)
                self._positive_auras_seen[aura_key] = set(auras)
                if character["auras"] == auras:
                    continue
                kind = "auras_set"
                payload = {"player_id": actor, "character_id": character_id, "auras": auras}
            elif fact.field == "aura":
                if not isinstance(fact.value, str) or character["defeated"] is True:
                    continue
                aura_key = (fact.side, fact.slot)
                if fact.value in self._positive_auras_seen.get(aura_key, set()):
                    continue
                # A single icon does not establish the entire aura set.
                # Preserve positive evidence using the existing no-op event.
                kind = "observation_unresolved"
                payload = {
                    "category": "character_auras", "reason": "complete_set_unverified",
                    "player_id": actor, "character_id": character_id,
                    "observed_element": fact.value, "scope": "positive_only",
                }
            elif fact.field == "active":
                if player["active_character"] == character_id or character["defeated"] is True:
                    continue
                kind = "active_character_changed"
                payload = {"player_id": actor, "character_id": character_id}
            else:
                if not isinstance(fact.value, int) or character[fact.field] == fact.value:
                    continue
                if fact.field == "energy" and character["defeated"] is True:
                    continue
                if (
                    fact.field == "energy"
                    and fact.capacity is not None
                    and self.character_energy_capacities(fact.side)[fact.slot] != fact.capacity
                ):
                    continue
                maximum = character.get(f"max_{fact.field}")
                if maximum is not None and fact.value > maximum:
                    continue
                kind = "character_state_observed"
                payload = {
                    "player_id": actor, "character_id": character_id, fact.field: fact.value,
                }
                if fact.field == "hp":
                    health_change = describe_health_change(character["hp"], fact.value)
                    if health_change is not None:
                        payload["health_observation"] = health_change
                        context = self._combat_context.context_for(at_ms, (actor, character_id))
                        if context:
                            payload["context_observations"] = [e.observation_id for e in context]
                if recovery:
                    payload.update(previous_hp=0, transition="observed_revival")
            if not proof_saved:
                self.record_proof_frame(at_ms, frame)
                proof_saved = True
            evidence = self.writer.observe(
                at_ms=at_ms, kind="character_state",
                value={
                    "actor_side": fact.side, "slot": fact.slot, "field": fact.field,
                    "value": fact.json_value(), "previous_sample_ms": previous_at_ms,
                    **({"capacity": fact.capacity} if fact.capacity is not None else {}),
                    **({"scope": "positive_only"} if fact.field == "aura" else {}),
                    **({"scope": "complete_set"} if fact.field == "aura_set" else {}),
                    **({"previous_hp": 0, "transition": "observed_revival"} if recovery else {}),
                },
                confidence=0.8, detector="character-state-two-sample-v1",
                region=character_fact_region(fact) if frame is not None else None,
            )
            self._journal("observation", at_ms, {
                "match_id": self.match_id, "kind": "character_state", "evidence": evidence,
            })
            self._append(
                at_ms=at_ms, kind=kind, actor=actor, payload=payload,
                confidence=0.8, evidence=[evidence],
            )
            if fact.field == "aura" and isinstance(fact.value, str):
                self._positive_auras_seen.setdefault((fact.side, fact.slot), set()).add(fact.value)
            elif fact.field == "hp" and fact.value == 0:
                # A confirmed defeat starts a new observation lifetime.
                # This is not an assertion that any specific aura was removed.
                self._positive_auras_seen.pop((fact.side, fact.slot), None)

    def record_opponent_row(
        self, at_ms: int, row: OpponentRow | None, frame: np.ndarray | None = None,
    ) -> None:
        if self.closed:
            return
        previous_at_ms = self._opponent_row.previous_at_ms
        bindings = self._portrait_tracks.push(at_ms, row)
        if not any(bindings):
            bindings = ()
        confirmed = self._opponent_row.push(at_ms, row, bindings)
        if confirmed is None:
            return
        if not self.variable_opponent_layout:
            self.variable_opponent_layout = True
            self._character_state.reset_side("opponent")
        self.record_proof_frame(at_ms, frame)
        value = confirmed.as_dict()
        if bindings:
            value.update(visible_track_ids=list(bindings), track_basis="adjacent_unique_portrait")
            value["portrait_hashes"] = [
                hashlib.sha256(p).hexdigest() if p is not None else None
                for p in confirmed.portraits
            ]
        evidence = self.writer.observe(
            at_ms=at_ms, kind="opponent_row",
            value={**value, "previous_sample_ms": previous_at_ms},
            confidence=0.8, detector="opponent-row-two-sample-v1",
            region=list(OPPONENT_ROW_REGION) if frame is not None else None,
        )
        self._journal("observation", at_ms, {
            "match_id": self.match_id, "kind": "opponent_row", "evidence": evidence,
        })
        self._append(
            at_ms=at_ms, kind="observation_unresolved", actor=self.opponent_id,
            payload={"category": "opponent_row", "reason": "stable_identity_unverified", **value},
            confidence=0.8, evidence=[evidence],
        )

    def record_character_roster(
        self,
        at_ms: int,
        roster: list[dict[str, Any]],
        frame: np.ndarray | None = None,
    ) -> None:
        if self.closed or at_ms - self._last_roster_observation_ms < 10_000:
            return
        if self.variable_opponent_layout:
            roster = [item for item in roster if item.get("actor_side") != "opponent"]
            if not roster:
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
                    "candidate_action": "effect_resolution_or_draw_animation_or_new_card_play",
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

    def _aggregate_action_hand_observations(self) -> list[dict[str, Any]]:
        return aggregate_action_hand_observations(self._hand_samples.observations)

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
        self, cards: list[dict[str, Any]], *, at_ms: int
    ) -> list[dict[str, Any]]:
        return reconcile_action_hand(
            cards, player=self.writer.state["players"][self.observer_id],
            events=self.writer.events, observer_id=self.observer_id,
            revision=str((self.writer.header.get("catalog") or {}).get("revision", "")),
            at_ms=at_ms,
        )

    def _resolve_new_action_identities(
        self, cards: list[dict[str, Any]], *, samples: int
    ) -> list[dict[str, Any]]:
        return resolve_new_action_identities(
            cards, samples=samples,
            revision=str((self.writer.header.get("catalog") or {}).get("revision", "")),
        )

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
        if not self._hand_samples.push(at_ms, cards, count_observation):
            return
        cards = self._aggregate_action_hand_observations()
        cards = self._reconcile_action_hand(cards, at_ms=at_ms)
        cards = self._resolve_new_action_identities(
            cards,
            samples=self._hand_samples.count,
        )
        fingerprint = self._hand_fingerprint(cards)
        if fingerprint == self._last_hand_snapshot:
            return
        confidence = min(
            (float(item.get("match", {}).get("confidence", 0.55)) for item in cards),
            default=0.55,
        )
        current_count = self.writer.state["players"][self.observer_id]["hand_count"]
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
        delta = 0 if current_count is None else observed_count - current_count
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
        if current_count is None:
            # Bootstrap only from stable geometry, never from an assumed hand
            # count or from a partial artwork list without count evidence.
            transition_is_credible = (
                count_observation is not None
                and count_observation.get("count") == observed_count
                and count_confidence >= 0.875
            )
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
        if current_count is not None and observed_count > current_count:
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
        elif current_count is not None and observed_count < current_count:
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
        if not self._field_dice.push(at_ms, faces):
            return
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
        if not self._field_dice.changed(faces):
            return

        self.record_proof_frame(at_ms, frame)
        previous = self._field_dice.last_emitted
        self._field_dice.last_emitted = faces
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
                "delta": dice_delta(previous, faces),
                "round": self.round_number,
                "battle_index": self.current_battle_index,
            },
            visibility="private",
            evidence=[evidence],
            confidence=confidence,
        )

    def _journal(self, record: str, at_ms: int, value: dict[str, Any]) -> None:
        item = {"record": record, "at_ms": at_ms, **value}
        if record == "match_started":
            item["header"] = self.writer.header
        elif record == "observation":
            observation = self.writer.observations[-1]
            if observation["id"] != item.get("evidence"):
                raise RuntimeError("Journal observation does not match ledger")
            item["observation"] = observation
        with self.journal_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush()
            if record in {"match_started", "match_saved"} or (
                record == "event" and item["event"]["kind"] in {"match_ended", "recording_ended"}
            ):
                os.fsync(stream.fileno())
        if self.trace is not None:
            if record == "observation":
                self.trace.ledger_observation(item["observation"])
            elif record in {"match_started", "event"}:
                assert self._trace_state is not None
                self.trace.ledger_event(item["event"], self._trace_state, self.writer.state)
                self._trace_state = deepcopy(self.writer.state)

    def trace_frame(self, analysis: Any) -> None:
        if self.trace is not None:
            self.trace.frame(analysis)
            if self.trace_level == "debug":
                self.trace.write("diagnostic", analysis.at_ms, detector="frame_analyzer",
                                 presence=analysis.presence, phase_score=analysis.phase_score,
                                 roster_candidates=[
                                     {"side": row.get("actor_side"), "slot": row.get("slot"),
                                      "candidates": row.get("candidates", [])[:3]}
                                     for row in (analysis.character_roster or [])])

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
        if not self._battle_counter.push(candidate):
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
        self._character_state.reset_side("opponent")
        self._items.reset_side("opponent")
        self._field.break_continuity()
        self._panels = PanelTracker(self._panels.max_gap_ms)
        self._combat_context.reset()
        gap = self._panels.max_gap_ms
        self._combat_cues = CombatCueEpisodes(max_gap_ms=gap, release_ms=max(750, 2 * gap))
        self._opponent_row.reset()
        self._portrait_tracks.reset()
        self.variable_opponent_layout = False
        self._positive_auras_seen = {
            key: value for key, value in self._positive_auras_seen.items() if key[0] != "opponent"
        }
        opponent_keys = [key for key in self._identified_characters if key[0] == "opponent"]
        for key in opponent_keys:
            self._identified_characters.pop(key, None)
            self._identified_character_promotion_metadata.pop(key, None)
        self._roster_vote_history = {key: value for key, value in self._roster_vote_history.items()
                                     if key[0] != "opponent"}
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
            self._last_hand_snapshot = None
        self.current_battle_round_starts += 1
        self._append(
            at_ms=int(segment["start_ms"]),
            kind="round_started",
            payload={
                "round": self.round_number,
                "phase": "roll",
                "battle_index": self.current_battle_index,
                "round_started_in_battle": self.current_battle_round_starts,
                **({"unobserved_round_draw": True} if self.current_battle_round_starts > 1 else {}),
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

    def discard_proof_frames(self) -> None:
        """Release private temporary evidence without fabricating a match end."""
        self._proof_frames.clear()
        if self._proof_temporary is not None:
            self._proof_temporary.cleanup()
            self._proof_temporary = None

    def end(self, boundary: BoundaryEvent, *, victory: bool = False) -> Path:
        try:
            result = self._end(boundary, victory=victory)
            if self.trace is not None:
                self.trace.close(boundary.at_ms, boundary.reason)
            return result
        finally:
            if self._trace_stream is not None:
                self._trace_stream.close()
            self.discard_proof_frames()

    def close_trace_stream(self) -> None:
        """Close an interrupted trace without fabricating a session ending."""
        if self._trace_stream is not None:
            self._trace_stream.close()

    def _end(self, boundary: BoundaryEvent, *, victory: bool = False) -> Path:
        if self.closed:
            raise RuntimeError("Match recorder is already closed")
        self.flush_pending()
        incomplete = boundary.reason in {"source_ended", "interrupted"}
        if not incomplete:
            # A missing counter is not evidence of a single-battle match.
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
        if victory and not incomplete:
            payload.update({"winner": self.observer_id, "result": "victory"})
        self._append(at_ms=boundary.at_ms,
                     kind="recording_ended" if incomplete else "match_ended", payload=payload)
        bundle = self.writer.bundle()
        verification = verify_bundle(bundle)
        if not verification["valid"]:
            raise RuntimeError(
                "Generated stream log failed verification: " + "; ".join(verification["errors"])
            )
        destination = self.output_directory / f"{self.match_id}.gil.json"
        if (self.output_directory / f"{self.match_id}.proof").exists():
            raise FileExistsError(f"Existing proof package for match: {self.match_id}")
        atomic_write_bytes(
            destination, (json.dumps(bundle, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
            overwrite=False,
        )
        self._journal(
            "match_saved",
            boundary.at_ms,
            {"match_id": self.match_id, "path": destination.name, "seal": bundle["seal"]},
        )
        if self.proof_report:
            try:
                self._publish_proof(destination)
            except (OSError, ValueError, RuntimeError) as error:
                # The verified ledger has already been saved. A failed report
                # must not lose the match or masquerade as a completed package.
                self.proof_error = type(error).__name__ + ": " + str(error)
        return destination

    def _publish_proof(self, destination: Path) -> None:
        final_path = self.output_directory / f"{self.match_id}.proof"
        if final_path.exists():
            raise FileExistsError(f"Proof destination already exists: {final_path.name}")
        source_sha256: str | None = None
        if self._proof_source_path is not None and self._proof_source_stat is not None:
            try:
                before = self._proof_source_path.stat()
                if (
                    before.st_size == self._proof_source_stat.st_size
                    and before.st_mtime_ns == self._proof_source_stat.st_mtime_ns
                ):
                    digest = file_sha256(self._proof_source_path)
                    after = self._proof_source_path.stat()
                    if (before.st_size, before.st_mtime_ns, before.st_ino) == (
                        after.st_size, after.st_mtime_ns, after.st_ino
                    ):
                        source_sha256 = digest
            except OSError:
                # The decoded-frame digest is still available if the original
                # local recording is gone or cannot be read.
                pass
        with tempfile.TemporaryDirectory(prefix=".gil-proof-", dir=self.output_directory) as temporary:
            staged = Path(temporary) / "package"
            build_live_proof_package(
                destination,
                self._proof_frames,
                staged,
                source_name=str(self.writer.header.get("source", {}).get("uri", "live-source")),
                source_sha256=source_sha256,
                analyzed_frames_sha256=self._analyzed_frames_digest.hexdigest(),
                analyzed_frame_count=self._analyzed_frame_count,
                redacted=True,
            )
            staged.rename(final_path)
        self.proof_path = final_path
