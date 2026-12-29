from __future__ import annotations

import hashlib
import json
import math
from typing import Any


def canonical_json(value: Any) -> str:
    """Serialize a value identically on every supported platform."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_value(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def strict_json_loads(raw: str | bytes) -> Any:
    """Reject ambiguous object keys and non-finite JSON numbers."""
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid_constant(value: str) -> None:
        raise ValueError(f"Non-finite JSON number: {value}")

    def finite_float(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"Non-finite JSON number: {value}")
        return number

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid_constant,
                      parse_float=finite_float)


def jcs_bytes(value: Any) -> bytes:
    """RFC 8785 canonical bytes; never used for legacy replay or catalog hashes."""
    import rfc8785

    return rfc8785.dumps(value)


def replay_seal(body: dict[str, Any]) -> str:
    if body.get("schema_version") == 4:
        return hashlib.sha256(jcs_bytes(body)).hexdigest()
    return sha256_value(body)


def proof_seal(body: dict[str, Any]) -> str:
    """Proof v1 uses legacy JSON; proof v2 uses RFC 8785."""
    if body.get("version") == 2:
        return hashlib.sha256(jcs_bytes(body)).hexdigest()
    return sha256_value(body)
