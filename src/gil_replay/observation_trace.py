"""Optional, append-only companion trace. It never drives replay decisions."""
from __future__ import annotations

import json
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, TextIO

from .field_tracking import fuse_field_facts

TRACE_VERSION = 1


def _plain(value: Any) -> Any:
    return asdict(value) if is_dataclass(value) and not isinstance(value, type) else value


def _semantic(value: Any) -> Any:
    """Drop detector diagnostics and binary descriptors from subject-matter logs."""
    if isinstance(value, dict):
        result = {k: _semantic(v) for k, v in value.items()
                  if k not in {"score", "confidence", "candidates", "portraits", "measurements",
                               "visibility_metrics", "card_candidates", "card_fingerprints",
                               "visual_hash"}
                  and not k.endswith(("_measurements", "_score", "_confidence", "_confidences",
                                      "_ratio", "_ratios", "_fractions", "_metrics"))}
        if isinstance(value.get("candidates"), list):
            result["candidates"] = [
                {k: candidate[k] for k in ("entity_id", "entity_kind", "name_en", "catalog_revision")
                 if k in candidate}
                for candidate in value["candidates"][:3] if isinstance(candidate, dict)
            ]
        return result
    if isinstance(value, tuple | list):
        return [_semantic(v) for v in value]
    if isinstance(value, bytes):
        return None
    return value


def state_diff(before: Any, after: Any, path: tuple[str, ...] = ()) -> Iterable[dict[str, Any]]:
    """Diff mappings without treating missing values as confirmed absence."""
    if before == after:
        return
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(before.keys() | after.keys()):
            yield from state_diff(before.get(key), after.get(key), (*path, str(key)))
    else:
        yield {"path": list(path), "before": before, "after": after,
               "change": "knowledge" if before is None or after is None else "value"}


class TraceWriter:
    """Stream records with stable IDs and bounded frame/UI bookkeeping."""

    def __init__(self, stream: TextIO, match_id: str, start_ms: int = 0, max_gap_ms: int = 750,
                 *, side_by_actor: dict[str, str] | None = None):
        self.stream = stream
        self.match_id = match_id
        self.seq = 0
        self._frames: dict[int, dict[str, str]] = {}
        self._sampled: dict[int, set[str]] = {}
        self._last_values: dict[str, tuple[Any, str, bool]] = {}
        self._observations: dict[str, str] = {}
        self._views: dict[str, dict[str, Any]] = {}
        self._pending: dict[str, tuple[Any, int]] = {}
        self._decisions: dict[str, tuple[Any, str]] = {}
        self._identifications: dict[tuple[Any, Any], dict[str, Any]] = {}
        self._roster_votes: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self._side_by_actor = dict(side_by_actor or {"player": "player", "opponent": "opponent"})
        self._last_frame_ms: int | None = None
        self.max_gap_ms = max_gap_ms
        self.write("session_started", start_ms, completeness="from_match_detection")

    def write(self, kind: str, at_ms: int, **data: Any) -> str:
        seq = self.seq
        record_id = f"{self.match_id}/trace-{seq:08d}"
        record = dict(schema_version=TRACE_VERSION, match_id=self.match_id, id=record_id,
                      seq=seq, kind=kind, at_ms=at_ms,
                      recorded_at_ms=max(at_ms, self._last_frame_ms or 0), **data)
        self.stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"),
                                     allow_nan=False) + "\n")
        self.stream.flush()
        self.seq += 1
        return record_id

    def frame(self, analysis: Any) -> None:
        """Record changes and one confirming sample per stable semantic value."""
        at = analysis.at_ms
        if self._last_frame_ms is not None and at - self._last_frame_ms > self.max_gap_ms:
            self.write("observation_gap", at, interval_ms=[self._last_frame_ms, at])
            self._pending.clear()
            self._last_values.clear()
        self._last_frame_ms = at
        self._ui(analysis)
        candidates: dict[str, list[Any]] = {}
        def add(key: str, value: Any) -> None:
            value = _semantic(value)
            group = candidates.setdefault(key, [])
            if value not in group:
                group.append(value)

        for fact in analysis.character_state:
            suffix = f":{fact.value}" if fact.field == "aura" else ""
            add(f"character:{fact.side}:{fact.slot}:{fact.field}{suffix}", _plain(fact))
        for item in analysis.extended.items:
            add(f"item:{item.side}:{item.slot}:{item.kind}:{item.key}", _plain(item))
        for item in fuse_field_facts(analysis.extended.field):
            slot = item.key
            add(f"field:{slot.side}:{slot.kind}:{slot.slot}", _plain(item))
        values = {key: group[0] if len(group) == 1 else {"alternatives": group}
                  for key, group in candidates.items()}
        if analysis.extended.panel is not None:
            values["panel"] = _plain(analysis.extended.panel)
        for cue in analysis.extended.cues:
            values[f"cue:{cue.id}"] = _plain(cue)
        for key, value in (("phase", analysis.phase), ("dice", analysis.field_dice),
                           ("presentation", analysis.card_presentation),
                           ("tuning", analysis.elemental_tuning),
                           ("battle", analysis.battle_counter),
                           ("banner", analysis.action_banner),
                           ("transition", None if analysis.transition_hint is None else
                            analysis.transition_hint.as_dict()),
                           ("phase_details", analysis.details or None),
                           ("opponent_row", None if analysis.opponent_row is None else
                            {"hp": analysis.opponent_row.hp, "target": analysis.opponent_row.target}),
                           ("hand", analysis.action_hand),
                           ("roster", analysis.character_roster),
                           ("controls", [_plain(c) for c in analysis.action_controls] or None)):
            if value is not None:
                values[key] = _semantic(value)
        # Values may contain per-frame scores or coordinates. Keep only semantic
        # evidence here; full detector diagnostics belong in DEBUG logging.
        for key, value in list(values.items()):
            if isinstance(value, dict):
                values[key] = {k: v for k, v in value.items()
                               if k not in {"score", "confidence", "candidates"}}
        refs: dict[str, str] = {}
        sampled: set[str] = set()
        for key, value in values.items():
            old = self._last_values.get(key)
            if old is None or old[0] != value:
                view = self._views.get(key)
                ref = self.write("observation", at, source=key, value=value,
                                 observed_at_ms=at, **({"view_id": view["id"]} if view else {}))
                if isinstance(value, dict) and "alternatives" in value:
                    self.write("recognition_conflict", at, source=key, evidence=[ref],
                               status="unresolved", reason="different_values_for_same_slot")
                self._last_values[key] = (deepcopy(value), ref, False)
                sampled.add(key)
            elif not old[2]:
                ref = self.write("observation", at, source=key, value=value,
                                 observed_at_ms=at, confirms=old[1])
                self._last_values[key] = (old[0], old[1], True)
                sampled.add(key)
            else:
                ref = old[1]
            refs[key] = ref
        # Disappearance is unknown, so do not emit a negative observation.
        self._last_values = {k: v for k, v in self._last_values.items() if k in values}
        self._decisions = {k: v for k, v in self._decisions.items() if k in values}
        self._frames[at] = refs
        self._sampled[at] = sampled
        while len(self._frames) > 4096:
            oldest = next(iter(self._frames))
            del self._frames[oldest]
            self._sampled.pop(oldest, None)

    def _sample_ref(self, at_ms: int, source: str) -> str | None:
        refs = self._frames.get(at_ms)
        if refs is None or source not in refs:
            return None
        sampled = self._sampled[at_ms]
        if source not in sampled:
            refs[source] = self.write("observation_confirmed", at_ms, source=source,
                                      observed_at_ms=at_ms, confirms=refs[source])
            sampled.add(source)
        return refs[source]

    def _ui(self, analysis: Any) -> None:
        at = analysis.at_ms
        views: dict[str, Any] = {}
        if analysis.phase:
            views["phase"] = {"type": analysis.phase}
        panel = analysis.extended.panel
        if panel is not None:
            views["panel"] = {"type": panel.kind, "target": _plain(panel.target),
                              "card_id": panel.card_id, "fields": list(panel.fields)}
        for key, obj in (("presentation", analysis.card_presentation),
                         ("tuning", analysis.elemental_tuning)):
            if obj:
                views[key] = {"type": key, "identity": obj.get("card_id")}
        for control in analysis.action_controls:
            key = f"control:{control.kind}:{control.slot}"
            views[key] = {"type": control.kind, "slot": control.slot, "state": control.state}
        if analysis.action_banner:
            views["banner"] = {"type": "action_banner",
                               "identity": analysis.action_banner.get("kind")}
        hp_slots = {(fact.side, fact.slot) for fact in analysis.character_state
                    if fact.field == "hp" and type(fact.value) is int}
        full_board = all((side, slot) in hp_slots for side in ("player", "opponent")
                         for slot in range(3))
        other_screen = analysis.phase in {"starting_hand", "reroll", "roll_result", "victory"}
        unobscured = (full_board and panel is None and not analysis.card_presentation
                      and not analysis.elemental_tuning)
        # Missing detections and background phase labels do not establish closure.
        for key in sorted(set(self._views) | set(views)):
            value = views.get(key)
            if value is None:
                if (not (other_screen or unobscured) or key == "phase"
                        or (key.startswith("control:") and (panel is not None
                            or analysis.card_presentation or analysis.elemental_tuning))):
                    self._pending.pop(key, None)
                    continue
                if key == "panel" and (analysis.card_presentation or analysis.elemental_tuning):
                    continue
                value = {"closed": True}
            current = self._views.get(key)
            if current and current["value"] == value:
                self._pending.pop(key, None)
                continue
            pending = self._pending.get(key)
            if pending is None or pending[0] != value:
                self._pending[key] = (deepcopy(value), at)
                continue
            self._pending.pop(key, None)
            if value.get("closed"):
                if current:
                    self.write("ui_closed", at, view_id=current["id"],
                               interval_ms=[pending[1], at])
                    del self._views[key]
            elif current and all(current["value"].get(k) == value.get(k)
                                 or current["value"].get(k) is None
                                 for k in ("type", "target", "identity")) and (
                    current["value"].get("card_id") in (None, value.get("card_id"))):
                self.write("ui_changed", at, view_id=current["id"], value=value)
                current["value"] = value
            else:
                if current:
                    self.write("ui_superseded", at, view_id=current["id"],
                               interval_ms=[pending[1], at])
                view_id = self.write("ui_detected", at, value=value,
                                     interval_ms=[pending[1], at],
                                     start="observed_interval")
                self._views[key] = {"id": view_id, "value": value}

    def ledger_observation(self, observation: dict[str, Any]) -> None:
        at = observation["at_ms"]
        value = observation["value"]
        kind = observation["kind"]
        source = None
        if isinstance(value, dict):
            if kind == "character_state":
                suffix = f":{value.get('value')}" if value.get("field") == "aura" else ""
                source = f"character:{value.get('actor_side')}:{value.get('slot')}:{value.get('field')}{suffix}"
            elif kind == "character_item":
                source = f"item:{value.get('side')}:{value.get('slot')}:{value.get('kind')}:{value.get('key')}"
            elif kind == "field_object" and isinstance(value.get("key"), dict):
                key = value["key"]
                source = f"field:{key.get('side')}:{key.get('kind')}:{key.get('slot')}"
            elif kind == "detail_panel":
                source = "panel"
            elif kind == "combat_cue":
                source = f"cue:{value.get('cue_id')}"
            elif kind == "character_roster":
                source = "roster"
        ref = self._sample_ref(at, source) if source else None
        ref = self.write("ledger_observation", at, observation_id=observation["id"],
                         detector=observation["detector"], value=_semantic(value),
                         same_frame_refs=[ref] if ref else [])
        self._observations[observation["id"]] = ref

    def tracker_decision(self, at_ms: int, source: str, value: Any, outcome: str) -> None:
        """Record the tracker result only when its disposition changes."""
        signature = (_semantic(value), outcome)
        if self._decisions.get(source) == signature:
            return
        self._decisions[source] = deepcopy(signature)
        ref = self._sample_ref(at_ms, source)
        self.write("decision", at_ms, source=source, outcome=outcome,
                   evidence=[ref] if ref else [], value=signature[0])

    def roster_vote(self, key: tuple[str, int], evidence: str, candidate: dict[str, Any]) -> None:
        votes = self._roster_votes.setdefault(key, [])
        votes.append({"candidate_id": str(candidate.get("entity_id")),
                      "evidence": self._observations.get(evidence)})
        del votes[:-30]

    def roster_decision(self, at_ms: int, key: tuple[str, int], outcome: str, reason: str,
                        selected: str | None = None) -> None:
        self.write("decision", at_ms, source="character_roster_consensus",
                   side=key[0], slot=key[1], outcome=outcome, reason=reason,
                   selected=selected, votes=self._roster_votes.get(key, []))

    def ledger_event(self, event: dict[str, Any], before: dict, after: dict) -> None:
        at = event["at_ms"]
        event_id = f"{self.match_id}/event-{event['seq']}"
        context = event["payload"].get("context_observations", [])
        if not isinstance(context, list):
            context = []
        context_refs = [self._observations[ref] for ref in context
                        if isinstance(ref, str) and ref in self._observations]
        self.write("decision", at, event_id=event_id, outcome="ledger_accepted",
                   evidence=[self._observations.get(ref, ref) for ref in event["evidence"]],
                   context_refs=context_refs, event_kind=event["kind"])
        self.write("game_event", at, event_id=event_id, event=event)
        if event["kind"] == "character_roster_reset":
            actor = event.get("actor")
            self._identifications = {key: value for key, value in self._identifications.items()
                                     if key[0] != actor}
            side = self._side_by_actor.get(actor) if actor is not None else None
            if side is not None:
                self._roster_votes = {key: value for key, value in self._roster_votes.items()
                                      if key[0] != side}
        if event["kind"] == "character_identified":
            key = (event.get("actor"), event["payload"].get("slot"))
            prior = self._identifications.get(key)
            if prior and prior["payload"].get("character_id") != event["payload"].get("character_id"):
                self.revision(prior["seq"], at, prior["payload"], event["payload"],
                              reason="character_identity_corrected",
                              evidence=[self._observations.get(ref, ref) for ref in event["evidence"]])
            self._identifications[key] = event
        for change in state_diff(before, after):
            if event["kind"] == "character_identified":
                change["change"] = "knowledge"
            self.write("state_update", at, event_id=event_id, **change)

    def revision(self, event_seq: int, at_ms: int, before: dict, after: dict, *,
                 reason: str, evidence: list[str]) -> None:
        """Record an established revision without creating a second game event."""
        if before != after:
            self.write("event_revision", at_ms, event_id=f"{self.match_id}/event-{event_seq}",
                       before=before, after=after, reason=reason, evidence=evidence)

    def close(self, at_ms: int, reason: str = "recording_ended") -> None:
        for view in self._views.values():
            self.write("ui_censored", at_ms, view_id=view["id"], reason="recording_ended")
        self.write("session_ended", at_ms, reason=reason)


def read_trace(path: Path, *, kinds: set[str] | None = None, start_ms: int | None = None,
               end_ms: int | None = None) -> Iterable[dict[str, Any]]:
    """Read a possibly interrupted trace; ignore only an incomplete final line."""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            record = json.loads(line)
            if record.get("schema_version") != TRACE_VERSION:
                raise ValueError("Unsupported trace schema version")
            if ((kinds is None or record["kind"] in kinds)
                    and (start_ms is None or record["at_ms"] >= start_ms)
                    and (end_ms is None or record["at_ms"] <= end_ms)):
                yield record
