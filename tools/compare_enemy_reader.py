"""Compare the working enemy reader with a pinned Git revision on local fixtures."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import types
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay import phone_enemy
from gil_replay.numeric_validation import FIXTURES, compare_numeric, read_numeric, render_profile


def baseline_module(ref: str) -> types.ModuleType:
    source = subprocess.check_output(
        ["git", "show", f"{ref}:src/gil_replay/phone_enemy.py"], text=True, encoding="utf-8"
    )
    module = types.ModuleType("gil_replay._baseline_enemy")
    module.__package__ = "gil_replay"
    module.__file__ = phone_enemy.__file__
    exec(compile(source, "<git baseline phone_enemy>", "exec"), module.__dict__)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", required=True)
    parser.add_argument("--fixtures", type=Path, default=Path("tests/fixtures"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    baseline = baseline_module(args.baseline_ref)
    from gil_replay import character_vision

    rows = []
    original = character_vision.observe_enemy
    try:
        for fixture in FIXTURES:
            path = args.fixtures / fixture.path
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
            for profile in ("native", "640-wide", "720p-letterbox"):
                frame = render_profile(rgb, profile)
                for label, reader in (("baseline", baseline.observe), ("candidate", phone_enemy.observe)):
                    character_vision.observe_enemy = reader
                    times = []
                    observed = {}
                    for _ in range(args.repeats):
                        start = time.perf_counter()
                        observed, _ = read_numeric(frame, fixture)
                        times.append((time.perf_counter() - start) * 1000)
                    expected = {k: v for k, v in fixture.expected.items() if k.startswith("opponent.hp.")}
                    rows.append(dict(fixture=fixture.path, profile=profile, reader=label,
                                     sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                     **compare_numeric(expected, observed),
                                     p50_ms=float(np.percentile(times, 50)),
                                     p95_ms=float(np.percentile(times, 95))))
    finally:
        character_vision.observe_enemy = original
    print(json.dumps(dict(baseline_ref=args.baseline_ref, repeats=args.repeats,
                          scope="numeric_reference_matrix_synthetic_resizes", rows=rows), indent=2))


if __name__ == "__main__":
    main()
