"""Read-only FFmpeg capture and raw RGB frame decoding."""
from __future__ import annotations

import math
import os
import queue
import subprocess
import threading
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
    inactivity_timeout: float | None = None,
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
    if inactivity_timeout is None:
        inactivity_timeout = 30.0 if desktop_source is not None or "://" in source else 0.0
    if not math.isfinite(inactivity_timeout) or inactivity_timeout < 0:
        raise ValueError("Inactivity timeout must be finite and nonnegative")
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
    stdout = process.stdout
    assert stdout is not None
    frame_size = width * height * 3
    index = 0
    stop = threading.Event()
    pending: queue.Queue[bytes | BaseException] = queue.Queue(maxsize=1)
    reader: threading.Thread | None = None

    def read_frames() -> None:
        # Only one queued frame plus one pending read. Backpressure must not
        # become an inactivity timeout while recognition processes a frame.
        while not stop.is_set():
            value: bytes | BaseException
            try:
                value = stdout.read(frame_size)
            except BaseException as error:
                value = error
            while not stop.is_set():
                try:
                    pending.put(value, timeout=0.1)
                    break
                except queue.Full:
                    continue
            if isinstance(value, BaseException) or len(value) != frame_size:
                return

    if inactivity_timeout:
        reader = threading.Thread(target=read_frames, name="gil-ffmpeg-reader", daemon=True)
        reader.start()
    try:
        while True:
            data: bytes | BaseException
            if reader is None:
                data = stdout.read(frame_size)
            else:
                try:
                    data = pending.get(timeout=inactivity_timeout)
                except queue.Empty as error:
                    raise TimeoutError("No complete frame received before inactivity timeout") from error
                if isinstance(data, BaseException):
                    raise data
            if not data:
                break
            if len(data) != frame_size:
                raise RuntimeError("Incomplete frame received from ffmpeg")
            frame = np.frombuffer(data, dtype=np.uint8).reshape((height, width, 3)).copy()
            yield round(index * 1000 / fps), frame
            index += 1
    except BaseException as error:
        stop.set()
        try:
            # Closing a buffered pipe during a blocked read can deadlock.
            # Stop the decoder first so the reader receives EOF.
            _stop_ffmpeg(process)
        except (OSError, subprocess.TimeoutExpired) as cleanup_error:
            error.add_note(f"ffmpeg cleanup failed: {cleanup_error}")
        finally:
            if reader is not None:
                reader.join(timeout=2)
            if reader is None or not reader.is_alive():
                stdout.close()
            else:
                error.add_note("FFmpeg reader did not stop after decoder cleanup")
        raise
    else:
        stop.set()
        if reader is not None:
            reader.join(timeout=2)
        stdout.close()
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


def _stop_ffmpeg(process: subprocess.Popen[bytes]) -> None:
    """Terminate an abandoned decoder, escalating if it does not exit."""
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
