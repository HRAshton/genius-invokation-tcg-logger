from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def require_media_tools() -> None:
    missing = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
    if missing:
        raise RuntimeError(f"Missing required executable(s): {', '.join(missing)}")


def parse_fraction(value: str | None) -> float | None:
    if not value or value == "0/0":
        return None
    if "/" not in value:
        return float(value)
    numerator, denominator = value.split("/", 1)
    denominator_value = float(denominator)
    if denominator_value == 0:
        return None
    return float(numerator) / denominator_value


def probe_video(video: Path) -> dict[str, Any]:
    require_media_tools()
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration,size,bit_rate:stream=index,codec_name,codec_type,width,height,"
        "r_frame_rate,avg_frame_rate,pix_fmt",
        "-of",
        "json",
        str(video),
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    raw = json.loads(completed.stdout)
    video_stream = next(
        (stream for stream in raw.get("streams", []) if stream.get("codec_type") == "video"),
        None,
    )
    if video_stream is None:
        raise RuntimeError(f"No video stream found in {video}")

    format_info = raw.get("format", {})
    return {
        "source_name": video.name,
        "duration_seconds": float(format_info.get("duration", 0.0)),
        "size_bytes": int(format_info.get("size", 0)),
        "bit_rate": int(format_info.get("bit_rate", 0)),
        "codec": video_stream.get("codec_name"),
        "width": int(video_stream.get("width", 0)),
        "height": int(video_stream.get("height", 0)),
        "pixel_format": video_stream.get("pix_fmt"),
        "reported_fps": parse_fraction(video_stream.get("avg_frame_rate")),
    }


def diagnostic_filter(redact: bool) -> str:
    filters: list[str] = []
    if redact:
        filters.extend(
            [
                "drawbox=x=0:y=0:w=iw*0.30:h=ih*0.14:color=black:t=fill",
                "drawbox=x=0:y=ih*0.83:w=iw*0.34:h=ih*0.17:color=black:t=fill",
                "drawbox=x=iw*0.77:y=ih*0.85:w=iw*0.23:h=ih*0.15:color=black:t=fill",
            ]
        )
    filters.append("scale=960:-2")
    return ",".join(filters)


def extract_frame(video: Path, timestamp: float, destination: Path, redact: bool = True) -> None:
    require_media_tools()
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{timestamp:.3f}",
        "-i",
        str(video),
        "-frames:v",
        "1",
        "-vf",
        diagnostic_filter(redact),
        "-q:v",
        "3",
        "-y",
        str(destination),
    ]
    subprocess.run(command, check=True)


def save_array_frame(frame: np.ndarray, destination: Path, redact: bool = True) -> None:
    """Save an analyzed RGB stream frame using the same privacy masks as FFmpeg."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(frame.astype(np.uint8), mode="RGB")
    if redact:
        width, height = image.size
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, round(width * 0.30), round(height * 0.14)), fill="black")
        draw.rectangle((0, round(height * 0.83), round(width * 0.34), height), fill="black")
        draw.rectangle(
            (round(width * 0.77), round(height * 0.85), width, height),
            fill="black",
        )
    if image.width > 960:
        target_height = round(image.height * 960 / image.width)
        image = image.resize((960, target_height), Image.Resampling.LANCZOS)
    image.save(destination, format="JPEG", quality=90, optimize=True)


def sample_times(
    duration: float,
    interval: float,
    annotated_times: Iterable[float] = (),
) -> list[float]:
    if duration <= 0:
        return []
    if interval <= 0:
        raise ValueError("interval must be greater than zero")

    values = {0.0, max(0.0, duration - 0.05)}
    cursor = interval
    while cursor < duration:
        values.add(round(cursor, 3))
        cursor += interval
    values.update(round(value, 3) for value in annotated_times if 0 <= value < duration)
    return sorted(values)


def frame_filename(timestamp: float) -> str:
    milliseconds = round(timestamp * 1000)
    return f"t_{milliseconds:09d}.jpg"
