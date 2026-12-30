"""Evaluate candidate numeric preprocessing on existing reference tiles.

Leave-one-tile-out and synthetic lighting are diagnostic only. Tiles may
share source frames, so this is not an independent accuracy estimate.
"""
from __future__ import annotations

import json
import time

import cv2
import numpy as np

from gil_replay.video_hp import _references
from gil_replay.visual_preprocessing import number_candidates


def perturb(tile: np.ndarray, condition: str) -> np.ndarray:
    rgb = cv2.cvtColor(tile, cv2.COLOR_GRAY2RGB).astype(np.float32)
    if condition == "dim":
        rgb *= .75
    elif condition == "glow":
        yy, xx = np.indices(tile.shape)
        glow = np.exp(-((xx - 12) ** 2 + (yy - 7) ** 2) / 35)[:, :, None]
        rgb += glow * np.asarray([45, 80, 130], dtype=np.float32)
    elif condition == "color":
        rgb *= np.asarray([1.15, .82, 1.05], dtype=np.float32)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def main() -> None:
    tiles, labels = _references()
    reference = [number_candidates(tile) for tile in tiles]
    report = {}
    for condition in ("native", "dim", "glow", "color"):
        for name in reference[0]:
            counts = {"correct": 0, "wrong": 0, "unknown": 0}
            times = []
            for index, tile in enumerate(tiles):
                start = time.perf_counter()
                sample = number_candidates(perturb(tile, condition))[name]
                scores: dict[int, float] = {}
                for other, refs in enumerate(reference):
                    if index == other:
                        continue
                    label = int(labels[other])
                    score = float(cv2.matchTemplate(sample, refs[name], cv2.TM_CCOEFF_NORMED)[0, 0])
                    scores[label] = max(scores.get(label, -1), score)
                ranked = sorted(scores.items(), key=lambda item: -item[1])
                if ranked[0][1] < .68 or ranked[0][1] - ranked[1][1] < .08:
                    counts["unknown"] += 1
                elif ranked[0][0] == int(labels[index]):
                    counts["correct"] += 1
                else:
                    counts["wrong"] += 1
                times.append((time.perf_counter() - start) * 1000)
            report[f"{condition}/{name}"] = {
                **counts, "p50_ms": float(np.percentile(times, 50)),
                "p95_ms": float(np.percentile(times, 95)),
            }
    print(json.dumps({"scope": "leave_one_tile_out_synthetic_not_independent",
                      "tiles": len(tiles), "timing": "all_candidates_and_matching",
                      "results": report}, indent=2))


if __name__ == "__main__":
    main()
