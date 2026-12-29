"""Recover recorded ledger prefixes without inventing observations or match endings."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .canonical import strict_json_loads
from .ledger import LedgerWriter, verify_bundle


class JournalError(ValueError):
    """The journal is malformed or lacks the records needed for recovery."""


def recover_journal(path: Path) -> dict[str, Any]:
    writers: dict[str, LedgerWriter] = {}
    observation_ids: dict[str, set[str]] = {}
    ended: set[str] = set()
    complete_matches: set[str] = set()
    saved: set[str] = set()
    truncated_tail = False
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            if not raw.endswith(b"\n"):
                # An interrupted append may leave a partial final record. Do not
                # guess its content, even when the remaining bytes parse as JSON.
                truncated_tail = True
                break
            try:
                item = strict_json_loads(raw)
                if not isinstance(item, dict):
                    raise JournalError("record must be an object")
                match_id = item.get("match_id")
                if not isinstance(match_id, str) or not match_id:
                    raise JournalError("missing match id")
                kind = item.get("record")
                if kind == "match_started":
                    if match_id in writers:
                        raise JournalError("duplicate match start")
                    header = item.get("header")
                    if not isinstance(header, dict):
                        raise JournalError("legacy journal lacks a recoverable header")
                    if header.get("schema_version") != 4:
                        raise JournalError("Unsupported replay schema version; recovery requires v4")
                    if header.get("match_id") != match_id:
                        raise JournalError("header match id mismatch")
                    writers[match_id] = LedgerWriter(header)
                    observation_ids[match_id] = set()
                elif match_id not in writers:
                    raise JournalError("record before match start")
                writer = writers[match_id]
                if match_id in saved:
                    raise JournalError("record after match publication")
                if kind in {"match_started", "event"}:
                    event = item["event"]
                    if match_id in ended:
                        raise JournalError("event after match end")
                    if not isinstance(event, dict):
                        raise JournalError("invalid event")
                    if (kind == "match_started") != (event.get("kind") == "match_started"):
                        raise JournalError("match start record mismatch")
                    if event.get("seq") != len(writer.events):
                        raise JournalError("event sequence mismatch")
                    evidence = event.get("evidence", [])
                    ids = observation_ids[match_id]
                    if not isinstance(evidence, list) or any(
                        not isinstance(value, str) or value not in ids for value in evidence
                    ):
                        raise JournalError("event references missing evidence")
                    replayed = writer.append(
                        at_ms=event["at_ms"], kind=event["kind"], payload=event["payload"],
                        actor=event.get("actor"), confidence=event["confidence"],
                        evidence=evidence, visibility=event["visibility"],
                    )
                    if replayed != event:
                        raise JournalError("event is not canonical")
                    if event["kind"] in {"match_ended", "recording_ended"}:
                        ended.add(match_id)
                    if event["kind"] == "match_ended":
                        complete_matches.add(match_id)
                elif kind == "observation":
                    if match_id in ended:
                        raise JournalError("observation after match end")
                    observation = item.get("observation")
                    if not isinstance(observation, dict):
                        raise JournalError("legacy journal lacks complete observation data")
                    if observation.get("seq") != len(writer.observations):
                        raise JournalError("observation sequence mismatch")
                    if observation.get("id") != item.get("evidence"):
                        raise JournalError("observation reference mismatch")
                    obs_id = writer.observe(
                        at_ms=observation["at_ms"], kind=observation["kind"],
                        value=observation["value"], confidence=observation["confidence"],
                        detector=observation["detector"], region=observation.get("region"),
                    )
                    if obs_id != observation["id"] or writer.observations[-1] != observation:
                        raise JournalError("observation is not canonical")
                    observation_ids[match_id].add(obs_id)
                elif kind == "match_saved":
                    if match_id not in ended:
                        raise JournalError("publication before match end")
                    if writer.bundle()["seal"] != item.get("seal"):
                        raise JournalError("published seal does not match journal")
                    saved.add(match_id)
                else:
                    raise JournalError(f"unknown record type: {kind!r}")
            except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
                raise JournalError(f"Journal line {number}: {error}") from error

    matches: list[dict[str, Any]] = []
    for match_id, writer in writers.items():
        bundle = writer.bundle()
        verification = verify_bundle(bundle)
        if not verification["valid"]:
            raise JournalError(f"{match_id}: invalid replay: {verification['errors']}")
        complete = match_id in complete_matches
        if match_id not in ended:
            # A prefix is useful for diagnosis, but is not a finished match
            # bundle. Remove its seal and format to prevent accidental use.
            bundle.pop("seal")
            bundle.pop("format")
        matches.append({
            "match_id": match_id,
            "complete": complete,
            "publication_recorded": match_id in saved,
            "bundle" if match_id in ended else "recovered_prefix": bundle,
        })
    return {
        "format": "gil-journal-recovery",
        "version": 1,
        "truncated_tail": truncated_tail,
        "matches": matches,
    }
