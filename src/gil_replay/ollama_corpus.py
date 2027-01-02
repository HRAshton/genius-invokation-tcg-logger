"""Bounded, offline sampling of segmented recordings for the Ollama probe.

Each immediate subdirectory is a session. Sample one segment per selected
session and never modify the recordings. Results are unlabelled proposals.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .ollama_probe import MODEL, analyze


def spread_indices(length: int, count: int) -> list[int]:
    """Choose at most count distinct, evenly spaced positions, in order."""
    if length < 0 or count < 1:
        raise ValueError("Invalid selection size")
    count = min(length, count)
    if count <= 1:
        return [length // 2] if count else []
    return [round(i * (length - 1) / (count - 1)) for i in range(count)]


def select_videos(root: Path, sessions: int) -> list[Path]:
    """Select a middle segment from each evenly spaced session."""
    groups = []
    for directory in sorted(root.iterdir()):
        if directory.is_dir():
            videos = sorted(p for p in directory.glob("*.mkv") if p.is_file())
            if videos:
                groups.append(videos)
    return [groups[i][len(groups[i]) // 2] for i in spread_indices(len(groups), sessions)]


def duration_ms(video: Path) -> int:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(video)],
        capture_output=True,
        check=True,
        timeout=30,
    )
    duration = float(json.loads(result.stdout)["format"]["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid video duration")
    return max(1, round(duration * 1000))


def read_window(
    video: Path, start_ms: int, images: int, fps: float
) -> list[tuple[int, np.ndarray]]:
    """Decode a bounded window; timestamps are relative to the source segment."""
    width, height = 640, 360
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-ss",
        str(start_ms / 1000),
        "-i",
        str(video),
        "-an",
        "-sn",
        "-dn",
        "-vf",
        f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
        "-frames:v",
        str(images),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    data = subprocess.run(command, capture_output=True, check=True, timeout=90).stdout
    size = width * height * 3
    if len(data) % size or len(data) > images * size:
        raise ValueError("Invalid decoded frame size")
    return [
        (
            start_ms + round(i * 1000 / fps),
            np.frombuffer(data, dtype=np.uint8, count=size, offset=i * size).reshape(
                height, width, 3
            ),
        )
        for i in range(len(data) // size)
    ]


def window_starts(duration: int, windows: int, images: int, fps: float) -> list[int]:
    if duration < 1 or windows < 1 or images < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid window settings")
    available = max(0, duration - math.ceil(images * 1000 / fps))
    if not available:
        return [0]
    return sorted({round(available * (i + 0.5) / windows) for i in range(windows)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory of session directories")
    parser.add_argument("--out", type=Path, required=True, help="New JSONL report")
    parser.add_argument("--sessions", type=int, default=4)
    parser.add_argument("--windows", type=int, default=2, help="Windows per segment")
    parser.add_argument("--images", type=int, default=2)
    parser.add_argument("--fps", type=float, default=2)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300, help="Seconds per request")
    args = parser.parse_args()
    if not (
        args.root.is_dir()
        and args.sessions >= 1
        and 1 <= args.windows <= 20
        and 1 <= args.images <= 8
        and math.isfinite(args.fps)
        and 0.1 <= args.fps <= 30
        and args.context > 0
        and math.isfinite(args.timeout)
        and args.timeout > 0
    ):
        parser.error("Invalid directory or sampling settings")
    videos = select_videos(args.root, args.sessions)
    if not videos:
        parser.error("No session MKV files found")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    latencies: list[int] = []
    with args.out.open("x", encoding="utf-8") as output:
        for video in videos:
            relative = str(video.relative_to(args.root))
            try:
                duration = duration_ms(video)
                starts = window_starts(duration, args.windows, args.images, args.fps)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                output.write(json.dumps({"video": relative, "error": str(error)}) + "\n")
                output.flush()
                counts["errors"] += 1
                continue
            for start in starts:
                record: dict[str, Any] = {"video": relative, "start_ms": start}
                try:
                    frames = read_window(video, start, args.images, args.fps)
                    record.update(
                        analyze(
                            frames, model=args.model, context=args.context, timeout=args.timeout
                        )
                    )
                    counts["proposals"] += 1
                    counts[f"phase:{record['proposal']['phase']}"] += 1
                    latencies.append(record["latency_ms"])
                    for request in record["tool_requests"]:
                        counts[f"tool:{request['tool']}"] += 1
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    TypeError,
                    subprocess.SubprocessError,
                ) as error:
                    record["error"] = str(error)
                    counts["errors"] += 1
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
    print(
        json.dumps(
            {
                "counts": dict(counts),
                "latency_ms": {"median": statistics.median(latencies), "max": max(latencies)}
                if latencies
                else None,
            },
            ensure_ascii=True,
        )
    )
    return 1 if counts["errors"] or not counts["proposals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
