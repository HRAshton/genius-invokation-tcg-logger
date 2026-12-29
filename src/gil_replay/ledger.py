from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any

from .canonical import sha256_value
from .catalog import CatalogError, validate_card_play_payload
from .state import ReplayError, apply_event, initial_state

if TYPE_CHECKING:
    from .catalog import CardCatalog


GENESIS_HASH = "0" * 64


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
        body["seal"] = sha256_value(body)
        return body


def verify_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []

    def invalid(message: str) -> dict[str, Any]:
        return {"valid": False, "errors": errors + [message], "final_state": None}

    if not isinstance(bundle, dict):
        return invalid("bundle must be an object")
    try:
        expected_seal = sha256_value({key: value for key, value in bundle.items() if key != "seal"})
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
        if not isinstance(observation, dict):
            return invalid(f"observation {index}: must be an object")
        if observation.get("seq") != index:
            errors.append(f"observation {index}: invalid sequence")
        observation_id = observation.get("id")
        if not isinstance(observation_id, str) or not observation_id:
            errors.append(f"observation {index}: invalid id")
            continue
        if observation_id in observation_ids:
            errors.append(f"observation {index}: duplicate id")
        observation_ids.add(observation_id)

    try:
        schema_version = int(header.get("schema_version", 1))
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
        if not isinstance(event, dict):
            return invalid(f"event {index}: must be an object")
        if event.get("seq") != index:
            errors.append(f"event {index}: invalid sequence")
        evidence = event.get("evidence", [])
        if not isinstance(evidence, list) or any(not isinstance(value, str) for value in evidence):
            return invalid(f"event {index}: invalid evidence references")
        if any(value not in observation_ids for value in evidence):
            errors.append(f"event {index}: missing evidence references")
        try:
            _validate_header_event_contract(header, event)
            state = apply_event(state, event)
        except (ReplayError, KeyError, TypeError, ValueError, AttributeError, OverflowError) as error:
            errors.append(f"event {index}: replay failed: {error}")
            break

    if bundle.get("final_state") != state:
        errors.append("final state mismatch")
    return {"valid": not errors, "errors": errors, "final_state": state}
