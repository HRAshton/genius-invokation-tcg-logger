from __future__ import annotations

import hashlib
import html
import json
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from .canonical import proof_seal, strict_json_loads
from .ledger import verify_bundle
from .media import extract_frame, probe_video

PROOF_EVENT_KINDS = frozenset(
    {
        "match_started",
        "match_ended",
        "battle_started",
        "battle_counter_observed",
        "battle_ended",
        "round_started",
        "phase_changed",
        "mulligan_selected",
        "dice_rolled",
        "dice_reroll_selected",
        "dice_pool_set",
        "dice_pool_observed",
        "turn_started",
        "cards_drawn",
        "card_played",
        "card_discarded",
        "card_tuned",
        "active_character_changed",
        "damage",
        "healing",
        "energy_changed",
        "character_state_observed",
        "player_counts_observed",
        "dice_spent",
        "dice_generated",
        "status_added",
        "status_updated",
        "status_removed",
        "summon_added",
        "summon_updated",
        "summon_removed",
        "support_added",
        "support_updated",
        "support_removed",
        "match_result_observed",
        "observation_unresolved",
        "character_identified",
        "hand_snapshot",
    }
)

EVENT_LABELS = {
    "match_started": "Match start",
    "match_ended": "Match end",
    "battle_started": "Battle start",
    "battle_counter_observed": "Battle X/Y counter",
    "battle_ended": "Battle end",
    "round_started": "Round start",
    "phase_changed": "Phase change",
    "mulligan_selected": "Starting-card replacement",
    "dice_rolled": "Rolled dice",
    "dice_reroll_selected": "Selected dice for reroll",
    "dice_pool_set": "Final dice pool",
    "dice_pool_observed": "Action-field dice pool",
    "turn_started": "Turn start",
    "cards_drawn": "Cards drawn",
    "card_played": "Played card",
    "card_discarded": "Discarded card",
    "card_tuned": "Elemental tuning",
    "active_character_changed": "Active character change",
    "damage": "Damage",
    "healing": "Healing",
    "energy_changed": "Energy change",
    "match_result_observed": "Match result",
    "observation_unresolved": "Unresolved observation",
    "character_identified": "Character identity",
    "hand_snapshot": "Visible hand snapshot",
}


@dataclass(frozen=True)
class ProofMoment:
    at_ms: int
    events: tuple[dict[str, Any], ...]
    evidence: tuple[str, ...]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _event_proof_time(event: dict[str, Any], observations: dict[str, dict[str, Any]]) -> int:
    event_at = int(event.get("at_ms", 0))
    candidates = [
        int(observations[value]["at_ms"])
        for value in event.get("evidence", [])
        if value in observations and "at_ms" in observations[value]
    ]
    if not candidates:
        return event_at
    return min(candidates, key=lambda value: abs(value - event_at))


def select_proof_moments(bundle: dict[str, Any]) -> list[ProofMoment]:
    observations = {
        str(item.get("id")): item for item in bundle.get("observations", []) if item.get("id")
    }
    grouped: dict[int, list[dict[str, Any]]] = {}
    evidence_by_time: dict[int, set[str]] = {}
    for event in bundle.get("events", []):
        if event.get("kind") not in PROOF_EVENT_KINDS:
            continue
        at_ms = _event_proof_time(event, observations)
        grouped.setdefault(at_ms, []).append(event)
        evidence_by_time.setdefault(at_ms, set()).update(str(x) for x in event.get("evidence", []))

    return [
        ProofMoment(
            at_ms=at_ms,
            events=tuple(sorted(grouped[at_ms], key=lambda item: int(item.get("seq", 0)))),
            evidence=tuple(sorted(evidence_by_time[at_ms])),
        )
        for at_ms in sorted(grouped)
    ]


def _format_time(at_ms: int) -> str:
    hours, remainder = divmod(max(0, at_ms), 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def _event_card(event: dict[str, Any]) -> str:
    kind = str(event.get("kind", "unknown"))
    actor = event.get("actor")
    actor_text = f" · {html.escape(str(actor))}" if actor is not None else ""
    confidence = float(event.get("confidence", 0.0))
    payload = html.escape(json.dumps(event.get("payload", {}), ensure_ascii=False, indent=2))
    visibility = html.escape(str(event.get("visibility", "unknown")))
    return (
        "<article class='event'>"
        f"<h3>{html.escape(EVENT_LABELS.get(kind, kind))}</h3>"
        f"<p class='event-meta'>event #{int(event.get('seq', 0))}{actor_text} · "
        f"confidence {confidence:.3f} · {visibility}</p>"
        f"<details><summary>{html.escape(kind)} · payload</summary><pre>{payload}</pre></details>"
        "</article>"
    )


def _name_from_hand_card(card: dict[str, Any]) -> str:
    match = card.get("match")
    if isinstance(match, dict) and match.get("name_en"):
        return str(match["name_en"])
    candidates = card.get("candidates")
    if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
        candidate = candidates[0]
        if candidate.get("name_en"):
            return f"Unresolved (top candidate: {candidate['name_en']})"
    return "Unresolved"


def _named_summary(bundle: dict[str, Any]) -> str:
    state = bundle.get("final_state", {})
    players = state.get("players", {}) if isinstance(state, dict) else {}
    character_rows: list[str] = []
    current_hand_rows: list[str] = []
    for player_id, player in players.items():
        if not isinstance(player, dict):
            continue
        characters = player.get("characters", {})
        if isinstance(characters, dict):
            for slot, character in enumerate(characters.values(), start=1):
                name = character.get("name_en") if isinstance(character, dict) else None
                character_rows.append(
                    "<tr>"
                    f"<td>{html.escape(str(player_id))}</td><td>{slot}</td>"
                    f"<td>{html.escape(str(name or 'Unresolved'))}</td></tr>"
                )
        for card in (
            player.get("visible_hand", []) if isinstance(player.get("visible_hand"), list) else []
        ):
            if not isinstance(card, dict):
                continue
            current_hand_rows.append(
                "<tr>"
                f"<td>{html.escape(str(player_id))}</td><td>{int(card.get('slot', 0)) + 1}</td>"
                f"<td>{html.escape(_name_from_hand_card(card))}</td></tr>"
            )

    snapshot_rows: list[str] = []
    played_rows: list[str] = []
    lifecycle_rows: list[str] = []
    unresolved_rows: list[str] = []
    for event in bundle.get("events", []):
        kind = event.get("kind")
        payload = event.get("payload", {})
        if kind == "hand_snapshot":
            stage = str(payload.get("stage", "unknown"))
            for card in payload.get("cards", []):
                if not isinstance(card, dict):
                    continue
                snapshot_rows.append(
                    "<tr>"
                    f"<td>{_format_time(int(event.get('at_ms', 0)))}</td>"
                    f"<td>{html.escape(stage)}</td>"
                    f"<td>{int(card.get('slot', 0)) + 1}</td>"
                    f"<td>{html.escape(_name_from_hand_card(card))}</td></tr>"
                )
        elif kind == "card_played":
            played_rows.append(
                "<tr>"
                f"<td>{_format_time(int(event.get('at_ms', 0)))}</td>"
                f"<td>{html.escape(str(event.get('actor', 'unknown')))}</td>"
                f"<td>{html.escape(str(payload.get('name_en', 'Unresolved')))}</td>"
                f"<td>{html.escape(str(payload.get('card_type', 'unknown')))}</td></tr>"
            )
        elif kind in {"cards_drawn", "card_tuned", "card_discarded"}:
            names = payload.get("names_en")
            if not isinstance(names, list):
                names = [payload["name_en"]] if payload.get("name_en") else []
            name_text = ", ".join(str(value) for value in names) or "Unresolved"
            lifecycle_rows.append(
                "<tr>"
                f"<td>{_format_time(int(event.get('at_ms', 0)))}</td>"
                f"<td>{html.escape(str(event.get('actor', 'unknown')))}</td>"
                f"<td>{html.escape(EVENT_LABELS.get(str(kind), str(kind)))}</td>"
                f"<td>{int(payload.get('count', 1))}</td>"
                f"<td>{html.escape(name_text)}</td></tr>"
            )
        elif kind == "observation_unresolved" and payload.get("category") in {
            "card_action",
            "card_tuning",
            "hand_count_decrease",
            "hand_count_transition",
        }:
            candidates = payload.get("candidates", [])
            top_name = (
                str(candidates[0].get("name_en"))
                if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict)
                else "None"
            )
            unresolved_rows.append(
                "<tr>"
                f"<td>{_format_time(int(event.get('at_ms', 0)))}</td>"
                f"<td>{html.escape(str(payload.get('category', 'unknown')))}</td>"
                f"<td>{html.escape(str(payload.get('reason', 'unknown')))}</td>"
                f"<td>{html.escape(top_name)}</td></tr>"
            )

    def table(headers: tuple[str, ...], rows: list[str], empty: str) -> str:
        head = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
        body = "".join(rows) or f"<tr><td colspan='{len(headers)}'>{html.escape(empty)}</td></tr>"
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    return (
        "<section class='named-summary'><h2>Recognized entities</h2>"
        "<h3>Character Cards</h3>"
        + table(("Player", "Slot", "English name"), character_rows, "No confirmed characters.")
        + "<h3>Initial, Final Starting, and Action Hand timeline</h3>"
        + table(
            ("Time", "Stage", "Slot", "English name"), snapshot_rows, "No visible hand snapshots."
        )
        + "<h3>Current visible local hand</h3>"
        + table(("Player", "Slot", "English name"), current_hand_rows, "No visible hand snapshot.")
        + "<h3>Played Cards</h3>"
        + table(
            ("Time", "Player", "English name", "Type"), played_rows, "No confirmed played cards."
        )
        + "<h3>Drawn, Tuned, and Discarded Cards</h3>"
        + table(
            ("Time", "Player", "Action", "Count", "English name"),
            lifecycle_rows,
            "No hand lifecycle events.",
        )
        + "<h3>Unresolved Card Transitions</h3>"
        + table(
            ("Time", "Category", "Reason", "Top candidate"),
            unresolved_rows,
            "No unresolved card transitions.",
        )
        + "</section>"
    )


def _render_report(
    *,
    bundle: dict[str, Any],
    verification: dict[str, Any],
    moments: list[ProofMoment],
    frame_records: list[dict[str, Any]],
    source: dict[str, Any],
    redacted: bool,
) -> str:
    header = bundle.get("header", {})
    records_by_at = {int(item["at_ms"]): item for item in frame_records}
    cards: list[str] = []
    for number, moment in enumerate(moments, start=1):
        frame = records_by_at[moment.at_ms]
        event_cards = "".join(_event_card(event) for event in moment.events)
        evidence = ", ".join(value[:12] for value in moment.evidence) or "no evidence link"
        cards.append(
            "<section class='moment'>"
            f"<div class='moment-title'><span class='number'>{number}</span>"
            f"<h2>{_format_time(moment.at_ms)}</h2></div>"
            f"<a href='{html.escape(frame['path'])}'><img loading='lazy' "
            f"src='{html.escape(frame['path'])}' alt='Frame at {_format_time(moment.at_ms)}'></a>"
            f"<p class='hash'>frame SHA-256: {html.escape(frame['sha256'])}<br>"
            f"evidence: {html.escape(evidence)}</p>"
            f"<div class='events'>{event_cards}</div>"
            "</section>"
        )

    detector = header.get("detector") or {}
    catalog = header.get("catalog") or {}
    validity_class = "ok" if verification.get("valid") else "bad"
    validity_text = (
        "bundle passed validation" if verification.get("valid") else "bundle failed validation"
    )
    privacy = (
        "Fixed privacy masks are applied to frames; identifying details may remain."
        if redacted
        else "Redaction is disabled by the caller."
    )
    source_name = html.escape(str(source.get("name", "unknown")))
    source_digest = (
        source.get("sha256") or source.get("analyzed_frames_sha256") or "not stored for live source"
    )
    source_digest_label = (
        "SHA-256 of the source video" if source.get("sha256") else "SHA-256 of analyzed frames"
    )
    manifest_note = "manifest.json hashes the HTML, copied log and each retained frame."
    if source.get("capture") == "seekable_source":
        manifest_note += (
            " The video was supplied when building this report; timestamp links and hashes "
            "do not establish that it produced the log."
        )
    named_summary = _named_summary(bundle)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
  <title>GIL - match evidence</title>
  <style>
    :root {{ color-scheme: dark; font-family: Inter, ui-sans-serif, system-ui, sans-serif; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0 auto; max-width: 1120px; padding: 28px; background: #0d1215; color: #edf2f4; }}
    h1, h2, h3, p {{ margin-top: 0; }}
    h1 {{ color: #f2d18a; margin-bottom: 8px; }}
    h2 {{ margin: 0; font-size: 1.25rem; color: #f2d18a; }}
    h3 {{ margin-bottom: 5px; font-size: 1rem; }}
    a {{ color: #78d4e4; }}
    .lead, .notice, .summary {{ background: #162127; border: 1px solid #2c424b; border-radius: 10px; padding: 14px 16px; }}
    .notice {{ border-left: 4px solid #efb95f; color: #dce5e8; }}
    .summary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 10px 24px; margin: 18px 0 30px; }}
    .named-summary {{ margin: 18px 0 30px; padding: 18px; background: #121a1e; border: 1px solid #273940; border-radius: 12px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 10px 0 18px; }}
    th, td {{ text-align: left; padding: 8px; border-bottom: 1px solid #2c424b; }}
    .summary p {{ margin: 0; overflow-wrap: anywhere; }}
    .label {{ color: #91a6ae; display: block; font-size: .82rem; }}
    .ok {{ color: #83d7a2; }} .bad {{ color: #ff8f8f; }}
    .moment {{ margin: 0 0 32px; padding: 18px; background: #121a1e; border: 1px solid #273940; border-radius: 12px; }}
    .moment-title {{ display: flex; align-items: center; gap: 10px; margin-bottom: 14px; }}
    .number {{ display: grid; place-items: center; width: 30px; height: 30px; border-radius: 50%; background: #6e552b; font-weight: 700; }}
    img {{ display: block; width: 100%; height: auto; border-radius: 8px; background: #000; }}
    .hash {{ margin: 10px 0 14px; color: #91a6ae; font: .75rem ui-monospace, monospace; overflow-wrap: anywhere; }}
    .events {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); gap: 10px; }}
    .event {{ padding: 12px; border-radius: 8px; background: #1a252a; }}
    .event-meta {{ color: #a8bac1; font-size: .82rem; margin-bottom: 8px; }}
    details summary {{ cursor: pointer; color: #78d4e4; }}
    pre {{ overflow-x: auto; white-space: pre-wrap; overflow-wrap: anywhere; background: #0b1012; padding: 10px; border-radius: 6px; }}
    footer {{ color: #91a6ae; font-size: .86rem; margin-top: 36px; }}
  </style>
</head>
<body>
  <h1>Genius Invokation Logger - key evidence</h1>
  <p class="lead">This report links log events to the source recording by timestamp and evidence references.</p>
  <p class="notice"><strong>Evidence boundary:</strong> {html.escape(privacy)} {html.escape(manifest_note)}
  SHA-256 detects file tampering, but without an external digital signature it does not prove who recorded the video.</p>
  <div class="summary">
    <p><span class="label">Match ID</span>{html.escape(str(header.get("match_id", "unknown")))}</p>
    <p><span class="label">Validation</span><strong class="{validity_class}">{html.escape(validity_text)}</strong></p>
    <p><span class="label">Source</span>{source_name}</p>
    <p><span class="label">{source_digest_label}</span>{html.escape(str(source_digest))}</p>
    <p><span class="label">Log seal</span>{html.escape(str(bundle.get("seal", "unknown")))}</p>
    <p><span class="label">Detector</span>{html.escape(str(detector.get("name", "unknown")))} {html.escape(str(detector.get("version", "")))}</p>
    <p><span class="label">Catalog</span>{html.escape(str(catalog.get("catalog_id", "not pinned")))}</p>
    <p><span class="label">Audit files</span><a href="match.gil.json">match.gil.json</a> - <a href="manifest.json">manifest.json</a></p>
  </div>
  {named_summary}
  {"".join(cards) if cards else '<p class="notice">No events selected for the proof report were found in the log.</p>'}
  <footer>Built locally at {html.escape(datetime.now(UTC).isoformat())}. The source video is not copied into this package.</footer>
</body>
</html>
"""


def _finalize_proof_package(
    *,
    log_path: Path,
    output: Path,
    bundle: dict[str, Any],
    verification: dict[str, Any],
    moments: list[ProofMoment],
    frame_records: list[dict[str, Any]],
    source: dict[str, Any],
    redacted: bool,
) -> dict[str, Any]:
    copied_log = output / "match.gil.json"
    shutil.copyfile(log_path, copied_log)
    report_path = output / "report.html"
    report_path.write_text(
        _render_report(
            bundle=bundle,
            verification=verification,
            moments=moments,
            frame_records=frame_records,
            source=source,
            redacted=redacted,
        ),
        encoding="utf-8",
    )

    manifest = {
        "format": "gil-proof-package",
        "version": 2 if bundle["schema_version"] == 4 else 1,
        "created_at": datetime.now(UTC).isoformat(),
        "redacted": redacted,
        "source": source,
        "log": {
            "path": "match.gil.json",
            "sha256": file_sha256(copied_log),
            "bundle_seal": bundle["seal"],
            "match_id": bundle.get("header", {}).get("match_id"),
        },
        "report": {"path": "report.html", "sha256": file_sha256(report_path)},
        "frames": frame_records,
    }
    manifest["seal"] = proof_seal(manifest)
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_proof_package(
    log_path: Path,
    video_path: Path,
    output: Path,
    *,
    redact: bool = True,
) -> dict[str, Any]:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Proof destination already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gil-proof-", dir=output.parent) as temporary:
        staged = Path(temporary) / "package"
        manifest = _build_seekable_proof_package(log_path, video_path, staged, redact=redact)
        verification = verify_proof_package(staged)
        if not verification["valid"]:
            raise ValueError("Generated proof failed verification: " + "; ".join(verification["errors"]))
        if output.exists():
            raise FileExistsError(f"Proof destination already exists: {output}")
        staged.rename(output)
    return manifest


def _build_seekable_proof_package(
    log_path: Path,
    video_path: Path,
    output: Path,
    *,
    redact: bool = True,
) -> dict[str, Any]:
    log_path = log_path.resolve()
    video_path = video_path.resolve()
    output = output.resolve()
    if not log_path.is_file():
        raise FileNotFoundError(log_path)
    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    bundle = strict_json_loads(log_path.read_text(encoding="utf-8"))
    verification = verify_bundle(bundle)
    if not verification["valid"]:
        raise ValueError(
            "Cannot create proof package from invalid log: " + "; ".join(verification["errors"])
        )

    metadata = probe_video(video_path)
    duration_ms = max(0, round(float(metadata["duration_seconds"]) * 1000))
    moments = select_proof_moments(bundle)
    output.mkdir(parents=True, exist_ok=True)
    frames_dir = output / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frame_records: list[dict[str, Any]] = []
    for index, moment in enumerate(moments, start=1):
        frame_at_ms = min(max(0, moment.at_ms), max(0, duration_ms - 50))
        relative_path = Path("frames") / f"{index:03d}_{frame_at_ms:010d}ms.jpg"
        destination = output / relative_path
        extract_frame(video_path, frame_at_ms / 1000.0, destination, redact=redact)
        frame_records.append(_frame_record(index, moment, frame_at_ms, relative_path, destination))

    source = {
        "name": video_path.name,
        "sha256": file_sha256(video_path),
        "size_bytes": video_path.stat().st_size,
        "duration_ms": duration_ms,
        "width": metadata["width"],
        "height": metadata["height"],
        "capture": "seekable_source",
    }
    return _finalize_proof_package(
        log_path=log_path,
        output=output,
        bundle=bundle,
        verification=verification,
        moments=moments,
        frame_records=frame_records,
        source=source,
        redacted=redact,
    )


def _frame_record(
    index: int,
    moment: ProofMoment,
    source_at_ms: int,
    relative_path: Path,
    destination: Path,
) -> dict[str, Any]:
    return {
        "index": index,
        "at_ms": moment.at_ms,
        "source_at_ms": source_at_ms,
        "path": relative_path.as_posix(),
        "sha256": file_sha256(destination),
        "event_seqs": [int(event.get("seq", 0)) for event in moment.events],
        "event_hashes": [str(event.get("hash", "")) for event in moment.events],
        "evidence": list(moment.evidence),
    }


def build_live_proof_package(
    log_path: Path,
    captured_frames: dict[int, Path],
    output: Path,
    *,
    source_name: str,
    source_sha256: str | None = None,
    analyzed_frames_sha256: str | None = None,
    analyzed_frame_count: int | None = None,
    redacted: bool = True,
) -> dict[str, Any]:
    """Build a proof package from frames retained while a non-seekable stream runs."""
    log_path = log_path.resolve()
    output = output.resolve()
    bundle = strict_json_loads(log_path.read_text(encoding="utf-8"))
    verification = verify_bundle(bundle)
    if not verification["valid"]:
        raise ValueError(
            "Cannot create proof package from invalid log: " + "; ".join(verification["errors"])
        )
    moments = select_proof_moments(bundle)
    if moments and not captured_frames:
        raise ValueError("No proof frames were retained from the live stream")

    output.mkdir(parents=True, exist_ok=True)
    frames_dir = output / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    available = sorted(captured_frames)
    frame_records: list[dict[str, Any]] = []
    for index, moment in enumerate(moments, start=1):
        source_at_ms = min(available, key=lambda value: abs(value - moment.at_ms))
        if abs(source_at_ms - moment.at_ms) > 2000:
            raise ValueError(f"No retained proof frame near {moment.at_ms} ms")
        relative_path = Path("frames") / f"{index:03d}_{source_at_ms:010d}ms.jpg"
        destination = output / relative_path
        shutil.copyfile(captured_frames[source_at_ms], destination)
        frame_records.append(_frame_record(index, moment, source_at_ms, relative_path, destination))

    source = {
        "name": source_name,
        "sha256": source_sha256,
        "analyzed_frames_sha256": analyzed_frames_sha256,
        "analyzed_frame_count": analyzed_frame_count,
        "capture": (
            "local_file_and_live_selected_frames"
            if source_sha256 is not None
            else "live_selected_frames"
        ),
        "note": (
            "The local source hash and key decoded frames are present."
            if source_sha256 is not None
            else "The complete live source was not retained; only key decoded frames are present."
        ),
    }
    return _finalize_proof_package(
        log_path=log_path,
        output=output,
        bundle=bundle,
        verification=verification,
        moments=moments,
        frame_records=frame_records,
        source=source,
        redacted=redacted,
    )


def verify_proof_package(output: Path, video_path: Path | None = None) -> dict[str, Any]:
    output = output.resolve()
    errors: list[str] = []
    warnings: list[str] = []

    def invalid(message: str) -> dict[str, Any]:
        return {"valid": False, "errors": errors + [message], "warnings": warnings}

    manifest_path = output / "manifest.json"
    if not manifest_path.is_file():
        return invalid("manifest.json is missing")
    try:
        manifest = strict_json_loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            return invalid("manifest must be an object")
        expected_seal = proof_seal({key: value for key, value in manifest.items() if key != "seal"})
    except (OSError, TypeError, ValueError, RecursionError) as error:
        return invalid(f"manifest cannot be read or verified: {error}")
    if manifest.get("seal") != expected_seal:
        errors.append("manifest seal mismatch")
    if (manifest.get("format") != "gil-proof-package" or type(manifest.get("version")) is not int
            or manifest["version"] not in {1, 2}):
        errors.append("unsupported proof manifest format or version")

    log = manifest.get("log")
    report = manifest.get("report")
    frames = manifest.get("frames")
    source = manifest.get("source")
    if not isinstance(log, dict) or not isinstance(report, dict):
        return invalid("log and report must be objects")
    if not isinstance(frames, list):
        return invalid("frames must be an array")
    if not isinstance(source, dict):
        return invalid("source must be an object")

    seen_paths: set[Path] = set()
    log_path: Path | None = None
    for record in [log, report, *frames]:
        if not isinstance(record, dict):
            errors.append("invalid package file record")
            continue
        relative = record.get("path")
        if not isinstance(relative, str) or not relative:
            errors.append("unsafe package path: <empty or invalid path>")
            continue
        try:
            path = (output / relative).resolve()
            portable = PurePosixPath(relative)
            if (portable.is_absolute() or PureWindowsPath(relative).drive or "\\" in relative
                    or ".." in portable.parts or not path.is_relative_to(output)):
                errors.append(f"unsafe package path: {relative}")
                continue
            if path in seen_paths or path == manifest_path.resolve():
                errors.append(f"duplicate or reserved package path: {relative}")
                continue
            seen_paths.add(path)
            if not path.is_file():
                errors.append(f"missing package file: {relative}")
                continue
            if file_sha256(path) != record.get("sha256"):
                errors.append(f"file hash mismatch: {relative}")
                continue
            if record is log:
                log_path = path
        except (OSError, ValueError, RuntimeError) as error:
            errors.append(f"package file cannot be verified: {relative}: {error}")

    if log_path is not None:
        try:
            bundle = strict_json_loads(log_path.read_text(encoding="utf-8"))
            result = verify_bundle(bundle)
            errors.extend(f"log: {value}" for value in result["errors"])
            if isinstance(bundle, dict) and bundle.get("seal") != log.get("bundle_seal"):
                errors.append("log bundle seal does not match manifest")
            if result["valid"]:
                expected_version = 2 if bundle["schema_version"] == 4 else 1
                if manifest["version"] != expected_version:
                    errors.append("proof version does not match replay schema")
                if log.get("match_id") != bundle["header"].get("match_id"):
                    errors.append("log match id does not match manifest")
                moments = select_proof_moments(bundle)
                if len(frames) != len(moments):
                    errors.append("proof frame count does not match selected log moments")
                for index, (record, moment) in enumerate(zip(frames, moments, strict=False), start=1):
                    if not isinstance(record, dict):
                        continue
                    if (
                        record.get("index") != index
                        or record.get("at_ms") != moment.at_ms
                        or record.get("event_seqs") != [int(event["seq"]) for event in moment.events]
                        or record.get("evidence") != list(moment.evidence)
                    ):
                        errors.append(f"proof frame {index}: log moment references do not match")
                    source_at = record.get("source_at_ms")
                    capture = source.get("capture")
                    if type(source_at) is not int or source_at < 0:
                        errors.append(f"proof frame {index}: invalid source timestamp")
                    elif capture == "seekable_source":
                        duration = source.get("duration_ms")
                        if type(duration) is not int or duration < 0 or source_at != min(
                            max(0, moment.at_ms), max(0, duration - 50)
                        ):
                            errors.append(f"proof frame {index}: inconsistent seekable timestamp")
                    elif capture in {"live_selected_frames", "local_file_and_live_selected_frames"}:
                        if abs(source_at - moment.at_ms) > 2000:
                            errors.append(f"proof frame {index}: source timestamp outside live tolerance")
                    else:
                        errors.append("unsupported proof capture type")
        except (OSError, TypeError, ValueError, KeyError, AttributeError, RecursionError) as error:
            errors.append(f"log cannot be verified: {error}")

    if source.get("capture") == "seekable_source":
        warnings.append("supplied recording is not independently linked to log generation")

    if video_path is not None:
        try:
            video_path = video_path.resolve()
            if not video_path.is_file():
                errors.append(f"source video is missing: {video_path}")
            else:
                expected_source_hash = source.get("sha256")
                if expected_source_hash is None:
                    warnings.append(
                        "complete source hash is unavailable; supplied video was not matched"
                    )
                elif file_sha256(video_path) != expected_source_hash:
                    errors.append("source video hash mismatch")
        except (OSError, ValueError, RuntimeError) as error:
            errors.append(f"source video cannot be verified: {error}")

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "manifest": manifest,
    }
