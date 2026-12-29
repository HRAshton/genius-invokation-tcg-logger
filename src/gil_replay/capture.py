"""Read-only FFmpeg capture and raw RGB frame decoding."""
from __future__ import annotations

import math
import os
import subprocess
from collections.abc import Iterator

import numpy as np


def _windows_desktop_capture_source(source: str) -> str | None:
    """Normalize a Windows desktop capture target into ffmpeg's gdigrab input."""
    if os.name != "nt":
        return None
    token = source.strip().lower()
    if token in {"desktop", "screen"}:
        return "desktop"
    if token.startswith(("desktop:", "screen:")):
        suffix = token.split(":", 1)[1]
        if not suffix or suffix.isdigit():
            return "desktop"
    return None


def iter_stream_frames(
    source: str,
    *,
    fps: float = 4.0,
    width: int = 960,
    height: int = 540,
    realtime: bool = False,
) -> Iterator[tuple[int, np.ndarray]]:
    """Decode a local file, direct media URL, or ffmpeg-supported stream."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and greater than zero")
    if width <= 0 or height <= 0:
        raise ValueError("frame dimensions must be positive")
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"]
    if realtime:
        command.append("-re")

    desktop_source = _windows_desktop_capture_source(source)
    if desktop_source is not None:
        command.extend(["-f", "gdigrab", "-framerate", str(fps), "-i", desktop_source])
    else:
        command.extend(["-i", source])

    command.extend(
        [
            "-an",
            "-sn",
            "-dn",
            "-vf",
            (
                f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
            ),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    assert process.stdout is not None
    frame_size = width * height * 3
    index = 0
    try:
        while True:
            data = process.stdout.read(frame_size)
            if not data:
                break
            if len(data) != frame_size:
                raise RuntimeError("Incomplete frame received from ffmpeg")
            frame = np.frombuffer(data, dtype=np.uint8).reshape((height, width, 3)).copy()
            yield round(index * 1000 / fps), frame
            index += 1
    except BaseException as error:
        process.stdout.close()
        try:
            _stop_ffmpeg(process)
        except (OSError, subprocess.TimeoutExpired) as cleanup_error:
            error.add_note(f"ffmpeg cleanup failed: {cleanup_error}")
        raise
    else:
        process.stdout.close()
        try:
            return_code = process.wait(timeout=5)
        except subprocess.TimeoutExpired as error:
            try:
                _stop_ffmpeg(process)
            except (OSError, subprocess.TimeoutExpired) as cleanup_error:
                error.add_note(f"ffmpeg cleanup failed: {cleanup_error}")
            raise RuntimeError("ffmpeg did not exit after end of stream") from error
        if return_code != 0:
            raise RuntimeError(f"ffmpeg stream failed with status {return_code}")


def _stop_ffmpeg(process: subprocess.Popen) -> None:
    """Terminate an abandoned decoder, escalating if it does not exit."""
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
