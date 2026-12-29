"""Preserve and replay the exact upstream metadata responses."""
from __future__ import annotations

import base64
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any
from uuid import uuid4

from .atomic_files import atomic_output
from .catalog_adapter import build_catalog_from_static_payloads

FORMAT = "gil-piovium-raw-v1"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def decode_response(raw: bytes) -> list[dict[str, Any]]:
    payload = json.loads(raw)
    if not isinstance(payload, dict) or payload.get("success") is not True:
        raise ValueError("Unsuccessful raw catalog response")
    data = payload.get("data")
    if not isinstance(data, list) or any(not isinstance(item, dict) for item in data):
        raise ValueError("Invalid raw catalog records")
    return data


def make_raw_bundle(
    characters: bytes, actions: bytes, endpoint: str, manifest: dict[str, Any]
) -> dict[str, Any]:
    for raw in (characters, actions):
        decode_response(raw)
    visual = [
        {
            "kind": kind,
            "id": str(item["id"]),
            "image_sha256": item["image_sha256"],
            "visual_hash": item["visual_hash"],
            "visual_hashes": item["visual_hashes"],
        }
        for kind, collection in (("card", manifest["cards"]), ("character", manifest["characters"]))
        for item in collection
    ]
    bundle = {
        "format": FORMAT,
        "endpoint": endpoint,
        "revision": digest(characters + b"\0" + actions),
        "fetched_at": manifest["fetched_at"],
        "responses": {
            name: {"sha256": digest(raw), "base64": base64.b64encode(raw).decode("ascii")}
            for name, raw in (("characters", characters), ("action_cards", actions))
        },
        "visual_index": manifest["visual_index"],
        "visual_entities": visual,
    }
    return bundle


def adapt_raw_catalog(source: Path, destination: Path) -> Path:
    """Rebuild a normalized catalog without accessing the network."""
    from .catalog import CardCatalog
    from .catalog_fetch import _write_json_atomic

    bundle = json.loads(source.read_text(encoding="utf-8"))
    if bundle.get("format") != FORMAT:
        raise ValueError("Unsupported raw catalog format")
    responses = []
    for name in ("characters", "action_cards"):
        entry = bundle["responses"][name]
        raw = base64.b64decode(entry["base64"], validate=True)
        if digest(raw) != entry["sha256"]:
            raise ValueError(f"Raw response checksum mismatch: {name}")
        responses.append(raw)
    revision = digest(responses[0] + b"\0" + responses[1])
    if revision != bundle["revision"]:
        raise ValueError("Raw catalog revision mismatch")
    manifest = build_catalog_from_static_payloads(
        decode_response(responses[0]), decode_response(responses[1]),
        revision=revision, endpoint=bundle["endpoint"],
    )
    visual = {(item["kind"], item["id"]): item for item in bundle["visual_entities"]}
    for kind, collection in (("card", manifest["cards"]), ("character", manifest["characters"])):
        for item in collection:
            entry = visual.pop((kind, str(item["id"])), None)
            if entry is None:
                raise ValueError(f"Missing visual metadata for {kind} {item['id']}")
            for key in ("image_sha256", "visual_hash", "visual_hashes"):
                item[key] = entry[key]
    if visual:
        raise ValueError("Unexpected visual metadata")
    index = bundle["visual_index"]
    name = index["path"]
    if not name or Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError("Invalid visual index path")
    index_source = source.parent / name
    if digest(index_source.read_bytes()) != index["sha256"]:
        raise ValueError("Visual index checksum mismatch")
    destination.parent.mkdir(parents=True, exist_ok=True)
    index_destination = destination.parent / name
    if index_destination.exists():
        if digest(index_destination.read_bytes()) != index["sha256"]:
            raise ValueError("Conflicting visual index")
    else:
        with atomic_output(index_destination) as output, index_source.open("rb") as input_stream:
            shutil.copyfileobj(input_stream, output)
        if digest(index_destination.read_bytes()) != index["sha256"]:
            raise ValueError("Copied visual index checksum mismatch")
    manifest["fetched_at"] = bundle["fetched_at"]
    manifest["visual_index"] = index
    # Keep the raw source reference only when it is available beside the output.
    if source.parent.resolve() == destination.parent.resolve():
        manifest["raw_source"] = {"path": source.name, "format": FORMAT}
    # Validate in the destination directory so relative index paths resolve.
    staged = destination.with_name(f".validate-{uuid4().hex}.json")
    try:
        _write_json_atomic(staged, manifest)
        CardCatalog.load(staged)
        _write_json_atomic(destination, manifest)
    finally:
        staged.unlink(missing_ok=True)
    return destination
