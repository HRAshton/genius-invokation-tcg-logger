"""Measure aura matching on synthetic perturbations of existing icon references.

These are self-reference stress tests, not independent game accuracy estimates.
"""
from __future__ import annotations

import json
import time

import numpy as np

from gil_replay.video_auras import _icons, read_aura


def cases():
    rng = np.random.default_rng(41)
    for label, icon in sorted(_icons().items()):
        for condition in ("native", "dim", "glow", "shift", "clipped"):
            frame = np.zeros((360, 772, 3), dtype=np.uint8)
            patch = rng.integers(60, 130, (21, 21, 3), dtype=np.uint8)
            dx = 2 if condition == "shift" else 0
            patch[2:19, 2+dx:19+dx] = icon
            if condition == "dim":
                patch = np.clip(patch.astype(np.float32) * .75, 0, 255).astype(np.uint8)
            if condition == "glow":
                yy, xx = np.indices((21, 21))
                glow = np.exp(-((xx - 14)**2 + (yy - 8)**2) / 30)
                patch = np.clip(patch.astype(np.float32) + glow[:, :, None]
                                * np.asarray([70, 35, 100]), 0, 255).astype(np.uint8)
            if condition == "clipped":
                patch[:, 8:15] = 255
            frame[90:111, 90:111] = patch
            yield label, condition, frame
    for condition in ("blank", "noise", "glow_only"):
        frame = np.zeros((360, 772, 3), dtype=np.uint8)
        patch = frame[90:111, 90:111]
        if condition == "noise":
            patch[:] = rng.integers(0, 256, patch.shape, dtype=np.uint8)
        elif condition == "glow_only":
            yy, xx = np.indices((21, 21))
            patch[:] = (220 * np.exp(-((xx - 10)**2 + (yy - 10)**2) / 30))[:, :, None]
        yield None, condition, frame


def main():
    rows = {}
    for label, condition, frame in cases():
        start = time.perf_counter()
        result = read_aura(frame, 100, 100)["element"]
        elapsed = (time.perf_counter() - start) * 1000
        row = rows.setdefault(condition, {"correct": 0, "wrong": 0, "unknown": 0, "ms": []})
        row["correct" if result == label else "unknown" if result is None else "wrong"] += 1
        row["ms"].append(elapsed)
    for row in rows.values():
        times = row.pop("ms")
        row.update(p50_ms=float(np.percentile(times, 50)), p95_ms=float(np.percentile(times, 95)))
    print(json.dumps({"scope": "synthetic_self_reference_not_independent", "results": rows},
                     indent=2))


if __name__ == "__main__":
    main()
