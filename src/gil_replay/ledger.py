from __future__ import annotations

import math
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from .canonical import jcs_bytes, replay_seal
from .catalog import CatalogError, validate_card_play_payload
from .state import ReplayError, apply_event, initial_state

if TYPE_CHECKING:
    from .catalog import CardCatalog


GENESIS_HASH = "0" * 64
SUPPORTED_SCHEMA_VERSIONS = {1, 2, 3, 4}


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _integer(value: Any) -> bool:
    return type(value) is int and value >= 0


def _confidence(value: Any) -> bool:
    return type(value) in {int, float} and 0 <= value <= 1


def _validate_header(header: dict[str, Any]) -> None:
    version = header.get("schema_version", 1)
    if type(version) is not int or version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ReplayError("Unsupported replay schema version")
    if not _text(header.get("match_id")):
        raise ReplayError("Invalid header match_id")
    players = header.get("players")
    if not isinstance(players, list) or any(
        not isinstance(player, dict) or not _text(player.get("id")) for player in players
    ):
        raise ReplayError("Invalid header players")


def _record_error(record: Any, index: int, *, observation: bool) -> str | None:
    if not isinstance(record, dict):
        return "must be an object"
    if not _integer(record.get("seq")) or record["seq"] != index:
        return "invalid sequence"
    if not _integer(record.get("at_ms")):
        return "invalid timestamp"
    if not _text(record.get("kind")) or not _confidence(record.get("confidence")):
        return "invalid kind or confidence"
    if observation:
        if not _text(record.get("id")) or not _text(record.get("detector")) or "value" not in record:
            return "missing observation metadata"
        if "region" not in record:
            return "missing observation region"
        region = record["region"]
        if region is not None and (
            not isinstance(region, list) or len(region) != 4 or
            any(type(value) is not int and (type(value) is not float or not math.isfinite(value))
                for value in region)
        ):
            return "invalid observation region"
    else:
        if ("actor" not in record or (record["actor"] is not None and not _text(record["actor"]))
                or not isinstance(record.get("payload"), dict) or not _text(record.get("visibility"))):
            return "missing or invalid event metadata"
        evidence = record.get("evidence")
        if (not isinstance(evidence, list) or any(not _text(value) for value in evidence)
                or len(set(evidence)) != len(evidence)):
            return "invalid or duplicate evidence references"
    return None


def _validate_header_event_contract(header: dict[str, Any], event: dict[str, Any]) -> None:
    if int(header.get("schema_version", 1)) < 3 or event.get("kind") != "card_played":
        return
    if event.get("actor") is None:
        raise ReplayError("card_played requires an actor")
    try:
        validate_card_play_payload(event.get("payload", {}))
    except CatalogError as error:
        raise ReplayError(str(error)) from error
    catalog = header.get("catalog")
    if not isinstance(catalog, dict):
        raise ReplayError("card_played requires a pinned catalog in the log header")
    catalog_ref = event["payload"]["catalog_ref"]
    for key in ("catalog_id", "game_version", "revision"):
        if str(catalog_ref.get(key)) != str(catalog.get(key)):
            raise ReplayError(f"card_played catalog_ref does not match header: {key}")


class LedgerWriter:
    def __init__(self, header: dict[str, Any]):
        self.header = deepcopy(header)
        self.header.setdefault("schema_version", 1)
        _validate_header(self.header)
        self.observations: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.state = initial_state(
            str(header["match_id"]),
            list(header["players"]),
            schema_version=int(self.header.get("schema_version", 1)),
        )

    def observe(
        self,
        *,
        at_ms: int,
        kind: str,
        value: Any,
        confidence: float,
        detector: str,
        region: list[float] | None = None,
    ) -> str:
        observation = {
            "id": f"obs-{len(self.observations):04d}",
            "seq": len(self.observations),
            "at_ms": int(at_ms),
            "kind": str(kind),
            "value": deepcopy(value),
            "confidence": round(float(confidence), 6),
            "detector": str(detector),
            "region": region,
        }
        record_error = _record_error(observation, len(self.observations), observation=True)
        if record_error:
            raise ReplayError(record_error)
        self.observations.append(observation)
        return observation["id"]

    def append(
        self,
        *,
        at_ms: int,
        kind: str,
        payload: dict[str, Any],
        actor: str | None = None,
        confidence: float = 1.0,
        evidence: list[str] | None = None,
        visibility: str = "public",
    ) -> dict[str, Any]:
        event = {
            "seq": len(self.events),
            "at_ms": int(at_ms),
            "kind": str(kind),
            "actor": actor,
            "payload": deepcopy(payload),
            "visibility": str(visibility),
            "confidence": round(float(confidence), 6),
            "evidence": list(evidence or []),
        }
        record_error = _record_error(event, len(self.events), observation=False)
        if record_error:
            raise ReplayError(record_error)
        _validate_header_event_contract(self.header, event)
        next_state = apply_event(self.state, event)
        self.events.append(event)
        self.state = next_state
        return event

    def append_card_played(
        self,
        *,
        at_ms: int,
        actor: str,
        card_id: str | int,
        catalog: CardCatalog,
        count: int = 1,
        confidence: float = 1.0,
        evidence: list[str] | None = None,
        visibility: str = "public",
        extra_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = catalog.played_card_payload(card_id, count=count)
        if extra_payload:
            protected = {"card_id", "name_en", "card_type", "card_subtypes", "count", "catalog_ref"}
            overlap = protected & extra_payload.keys()
            if overlap:
                raise ReplayError(
                    "Cannot override catalog-derived fields: " + ", ".join(sorted(overlap))
                )
            payload.update(deepcopy(extra_payload))
        return self.append(
            at_ms=at_ms,
            kind="card_played",
            actor=actor,
            payload=payload,
            confidence=confidence,
            evidence=evidence,
            visibility=visibility,
        )

    def bundle(self) -> dict[str, Any]:
        body = {
            "format": "gil-replay",
            "schema_version": int(self.header.get("schema_version", 1)),
            "header": deepcopy(self.header),
            "observations": deepcopy(self.observations),
            "events": deepcopy(self.events),
            "final_state": deepcopy(self.state),
        }
        body["seal"] = replay_seal(body)
        return body


def verify_bundle(bundle: dict[str, Any], *, catalog: CardCatalog | None = None) -> dict[str, Any]:
    errors: list[str] = []

    def invalid(message: str) -> dict[str, Any]:
        return {"valid": False, "errors": errors + [message], "final_state": None}

    if not isinstance(bundle, dict):
        return invalid("bundle must be an object")
    version = bundle.get("schema_version")
    if type(version) is not int or version not in SUPPORTED_SCHEMA_VERSIONS:
        return invalid("unsupported replay schema version")
    try:
        expected_seal = replay_seal({key: value for key, value in bundle.items() if key != "seal"})
    except (TypeError, ValueError, OverflowError, RecursionError) as error:
        return invalid(f"invalid canonical bundle: {error}")
    if bundle.get("seal") != expected_seal:
        errors.append("bundle seal mismatch")
    if bundle.get("format") != "gil-replay":
        errors.append("invalid bundle format")

    observations = bundle.get("observations")
    events = bundle.get("events")
    header = bundle.get("header")
    if not isinstance(observations, list):
        return invalid("observations must be an array")
    if not isinstance(events, list):
        return invalid("events must be an array")
    if not isinstance(header, dict):
        return invalid("header must be an object")

    observation_ids: set[str] = set()
    for index, observation in enumerate(observations):
        record_error = _record_error(observation, index, observation=True)
        if record_error:
            return invalid(f"observation {index}: {record_error}")
        observation_id = observation.get("id")
        if not isinstance(observation_id, str) or not observation_id:
            errors.append(f"observation {index}: invalid id")
            continue
        if observation_id in observation_ids:
            errors.append(f"observation {index}: duplicate id")
        observation_ids.add(observation_id)

    try:
        _validate_header(header)
        schema_version = header.get("schema_version", 1)
        if bundle.get("schema_version") != schema_version:
            errors.append("bundle schema version does not match header")
        state = initial_state(
            str(header["match_id"]),
            list(header["players"]),
            schema_version=schema_version,
        )
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as error:
        return invalid(f"invalid header: {error}")

    for index, event in enumerate(events):
        record_error = _record_error(event, index, observation=False)
        if record_error:
            return invalid(f"event {index}: {record_error}")
        evidence = event.get("evidence", [])
        if not isinstance(evidence, list) or any(not isinstance(value, str) for value in evidence):
            return invalid(f"event {index}: invalid evidence references")
        if any(value not in observation_ids for value in evidence):
            errors.append(f"event {index}: missing evidence references")
        try:
            _validate_header_event_contract(header, event)
            if catalog is not None and schema_version >= 3 and event["kind"] == "card_played":
                payload = event["payload"]
                expected = catalog.played_card_payload(payload["card_id"], count=payload.get("count", 1))
                for field in ("name_en", "card_type", "card_subtypes", "catalog_ref"):
                    if payload[field] != expected[field]:
                        raise ReplayError(f"card_played differs from supplied catalog: {field}")
            state = apply_event(state, event)
        except (ReplayError, KeyError, TypeError, ValueError, AttributeError, OverflowError) as error:
            errors.append(f"event {index}: replay failed: {error}")
            break

    if bundle.get("final_state") != state or (
        version == 4 and jcs_bytes(bundle.get("final_state")) != jcs_bytes(state)
    ):
        errors.append("final state mismatch")
    return {"valid": not errors, "errors": errors, "final_state": state}
