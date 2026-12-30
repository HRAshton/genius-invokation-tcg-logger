"""Measure trace overhead on a repeated synthetic observation sequence."""
from __future__ import annotations

import argparse
import json
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

from gil_replay.analysis import FrameAnalysis
from gil_replay.boundaries import BoundaryEvent
from gil_replay.character_tracking import CharacterFact
from gil_replay.recorder import MatchRecorder


def measure(root: Path, level: str, frames: int) -> dict[str, float | int]:
    recorder = MatchRecorder(
        output_directory=root, journal_path=root / f"{level}.journal.ndjson",
        session_id="benchmark", match_number=1, match_id=level, observer_id="player",
        opponent_id="opponent", source="synthetic", fps=4, trace_level=level,
        boundary=BoundaryEvent("match_started", 0, "synthetic", 0))
    facts = (CharacterFact("player", 0, "hp", 7),)
    tracemalloc.start()
    times = []
    try:
        for index in range(frames):
            at = index * 250
            analysis = FrameAnalysis(at, {"score": 1}, "action_phase", 1, {},
                                     character_state=facts)
            start = time.perf_counter()
            recorder.trace_frame(analysis)
            recorder.record_character_state(at, facts)
            times.append((time.perf_counter() - start) * 1000)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        recorder.end(BoundaryEvent("match_ended", frames * 250, "source_ended", frames * 250))
    return dict(frames=frames, p50_ms=float(np.percentile(times, 50)),
                p95_ms=float(np.percentile(times, 95)), peak_python_bytes=peak,
                trace_bytes=recorder.trace_path.stat().st_size if recorder.trace_path else 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=1000)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("--frames must be at least 2")
    with tempfile.TemporaryDirectory() as directory:
        result = {level: measure(Path(directory), level, args.frames)
                  for level in ("normal", "detailed", "debug")}
    print(json.dumps({"scope": "synthetic_repeated_observation_no_image_analysis",
                      "results": result}, indent=2))


if __name__ == "__main__":
    main()
