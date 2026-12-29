from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def load_timeline(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"segments": [], "events": []}
    return json.loads(path.read_text(encoding="utf-8"))


def timeline_times(timeline: dict[str, Any]) -> list[float]:
    values: list[float] = []
    for event in timeline.get("events", []):
        if "at" in event:
            values.append(float(event["at"]))
    for segment in timeline.get("segments", []):
        if "start" in segment:
            values.append(float(segment["start"]))
        if "end" in segment:
            values.append(float(segment["end"]))
    return values


def _format_time(seconds: float) -> str:
    minutes, remainder = divmod(seconds, 60)
    return f"{int(minutes):02d}:{remainder:05.2f}"


def build_report(
    destination: Path,
    metadata: dict[str, Any],
    timeline: dict[str, Any],
    frames: list[tuple[float, Path]],
    redacted: bool,
) -> None:
    segments = "".join(
        "<tr>"
        f"<td>{html.escape(str(item.get('label', 'unknown')))}</td>"
        f"<td>{_format_time(float(item.get('start', 0)))}</td>"
        f"<td>{_format_time(float(item.get('end', 0)))}</td>"
        f"<td>{html.escape(str(item.get('confidence', 'unreviewed')))}</td>"
        "</tr>"
        for item in timeline.get("segments", [])
    )
    events = "".join(
        "<tr>"
        f"<td>{_format_time(float(item.get('at', 0)))}</td>"
        f"<td>{html.escape(str(item.get('kind', 'unknown')))}</td>"
        f"<td>{html.escape(str(item.get('value', '')))}</td>"
        f"<td>{html.escape(str(item.get('status', 'candidate')))}</td>"
        "</tr>"
        for item in timeline.get("events", [])
    )
    cards = "".join(
        "<figure>"
        f"<img loading='lazy' src='{html.escape(path.as_posix())}' alt='Frame at {_format_time(at)}'>"
        f"<figcaption>{_format_time(at)}</figcaption>"
        "</figure>"
        for at, path in frames
    )

    metadata_json = html.escape(json.dumps(metadata, indent=2, ensure_ascii=False))
    privacy_text = (
        "Player-identifying regions are masked." if redacted else "Redaction is disabled."
    )
    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>GIL replay diagnostic report</title>
  <style>
    :root {{ color-scheme: dark; font-family: Inter, system-ui, sans-serif; }}
    body {{ margin: 0 auto; max-width: 1200px; padding: 32px; background: #11161a; color: #edf3f5; }}
    h1, h2 {{ color: #f4d38a; }}
    .notice {{ padding: 12px 16px; background: #1d2a30; border-left: 4px solid #57b8c8; }}
    table {{ width: 100%; border-collapse: collapse; margin: 12px 0 28px; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid #36464d; text-align: left; }}
    .frames {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; }}
    figure {{ margin: 0; background: #1a2227; border-radius: 8px; overflow: hidden; }}
    img {{ display: block; width: 100%; }}
    figcaption {{ padding: 8px 10px; color: #b7c4ca; }}
    pre {{ overflow-x: auto; background: #0a0d0f; padding: 16px; border-radius: 8px; }}
  </style>
</head>
<body>
  <h1>Genius Invokation Logger: replay diagnostic</h1>
  <p class="notice">{html.escape(privacy_text)} Timeline labels are bootstrap annotations, not detector output.</p>
  <h2>Media metadata</h2>
  <pre>{metadata_json}</pre>
  <h2>Phase segments</h2>
  <table><thead><tr><th>Phase</th><th>Start</th><th>End</th><th>Confidence</th></tr></thead><tbody>{segments}</tbody></table>
  <h2>Candidate events</h2>
  <table><thead><tr><th>Time</th><th>Kind</th><th>Value</th><th>Status</th></tr></thead><tbody>{events}</tbody></table>
  <h2>Diagnostic frames</h2>
  <div class="frames">{cards}</div>
</body>
</html>
"""
    destination.write_text(document, encoding="utf-8")
