from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

from .calibration import CalibrationProfiles
from .stream import run_stream_logger


def _default_match_id(video: Path, metadata: dict[str, Any] | None = None) -> str:
    """Build a stable, filesystem-safe identifier for an offline recording."""
    stat = video.stat()
    material = f"{video.name}|{stat.st_size}|{stat.st_mtime_ns}"
    if metadata is not None:
        material += "|" + json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    return "local-" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:20]


def build_auto_bundle(
    video: Path,
    *,
    observer_id: str,
    opponent_id: str,
    match_id: str | None = None,
    fps: float = 4.0,
    catalog: Any | None = None,
    profiles: CalibrationProfiles | None = None,
) -> dict[str, Any]:
    """Analyze a recording with the same canonical pipeline as ``stream``."""
    resolved_video = video.resolve()
    resolved_match_id = match_id or _default_match_id(resolved_video)
    with tempfile.TemporaryDirectory(prefix="gil-auto-log-") as temporary:
        output_directory = Path(temporary)
        summary = run_stream_logger(
            str(resolved_video),
            output_directory,
            observer_id=observer_id,
            opponent_id=opponent_id,
            fps=fps,
            catalog=catalog,
            proof_reports=False,
            match_id=resolved_match_id,
            **(profiles.stream_kwargs() if profiles else {}),
        )
        matches = [Path(value) for value in summary["matches"]]
        if len(matches) != 1:
            raise RuntimeError(
                "auto-log requires exactly one detected match; "
                f"the canonical analyzer detected {len(matches)}"
            )
        return json.loads(matches[0].read_text(encoding="utf-8"))
