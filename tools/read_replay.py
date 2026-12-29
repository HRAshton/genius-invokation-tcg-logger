"""Independent reader for GIL replay v3/v4 and proof v1/v2.

No gil_replay imports, catalog, image decoder, or network access. For v4/v2,
install rfc8785; legacy input uses only the standard library. This example
checks transport integrity, not recognition accuracy or full semantic replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "Duplicate JSON key")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"Non-finite JSON number: {value}")

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique,
                      parse_constant=reject_constant)


def check_seal(value):
    body = {key: item for key, item in value.items() if key != "seal"}
    jcs = (
        (value.get("format") == "gil-replay" and value.get("schema_version") == 4)
        or (value.get("format") == "gil-proof-package" and value.get("version") == 2)
    )
    if jcs:
        try:
            import rfc8785
        except ImportError as error:
            raise ValueError("Install rfc8785 to verify v4 replays or v2 proofs") from error
        canonical = rfc8785.dumps(body)
    else:
        canonical = json.dumps(body, sort_keys=True, ensure_ascii=False,
                               separators=(",", ":"), allow_nan=False).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    require(value.get("seal") == digest, "Seal mismatch")


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_replay(path):
    value = read(path)
    require(value["format"] == "gil-replay" and value["schema_version"] in {3, 4},
            "Unsupported replay version")
    check_seal(value)
    header, state = value["header"], value["final_state"]
    require(header["schema_version"] == state["schema_version"] == value["schema_version"],
            "Inconsistent replay version")
    require(header["match_id"] == state["match_id"], "Inconsistent match ID")
    observations = {}
    for index, item in enumerate(value["observations"]):
        require(item["seq"] == index and item["id"] not in observations,
                "Invalid observation sequence or duplicate ID")
        observations[item["id"]] = item
    for index, event in enumerate(value["events"]):
        require(event["seq"] == index, "Invalid event sequence")
        require(all(ref in observations for ref in event["evidence"]),
                "Missing evidence reference")
    return value


def read_proof(root):
    root = root.resolve()
    manifest = read(root / "manifest.json")
    require(manifest["format"] == "gil-proof-package" and manifest["version"] in {1, 2},
            "Unsupported proof version")
    check_seal(manifest)
    seen = {root / "manifest.json"}

    def check_file(record):
        name = record["path"]
        relative = PurePosixPath(name)
        require(not relative.is_absolute() and not PureWindowsPath(name).drive
                and ".." not in relative.parts and "\\" not in name,
                "Unsafe proof file path")
        path = (root / relative).resolve()
        require(path.is_relative_to(root) and path not in seen, "Unsafe or duplicate proof file")
        seen.add(path)
        require(file_digest(path) == record["sha256"], "File hash mismatch")
        return path

    replay = read_replay(check_file(manifest["log"]))
    require(manifest["version"] == (2 if replay["schema_version"] == 4 else 1),
            "Proof version does not match replay schema")
    require(replay["seal"] == manifest["log"]["bundle_seal"], "Log seal mismatch")
    require(replay["header"]["match_id"] == manifest["log"]["match_id"], "Match ID mismatch")
    check_file(manifest["report"])
    ids = {item["id"] for item in replay["observations"]}
    for index, frame in enumerate(manifest["frames"], 1):
        check_file(frame)
        require(frame["index"] == index, "Invalid frame index")
        require(all(type(seq) is int and 0 <= seq < len(replay["events"])
                    for seq in frame["event_seqs"]), "Invalid frame event reference")
        require(all(ref in ids for ref in frame["evidence"]), "Invalid frame evidence reference")
    return replay


def summarize(value):
    return {"match_id": value["header"]["match_id"], "round": value["final_state"]["round"],
            "winner": value["final_state"]["winner"], "events": len(value["events"]),
            "observations": len(value["observations"]),
            "private_events": sum(event["visibility"] == "private" for event in value["events"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Replay JSON or proof directory")
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(read_proof(args.input) if args.input.is_dir()
                                   else read_replay(args.input)), ensure_ascii=True))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.exit(1, f"Invalid GIL input: {error}\n")
