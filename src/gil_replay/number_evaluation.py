"""Evaluate calibrated foreground masks without changing live recognition."""
from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .digit_reader import read_masked_number


def evaluate_numbers(
    samples: Sequence[tuple[str, np.ndarray, int | None]],
    templates: Mapping[int, Sequence[np.ndarray]], *, min_score: float, min_margin: float,
) -> dict[str, Any]:
    """Evaluate labelled masks by episode. None denotes a negative example."""
    counts = {"correct": 0, "wrong": 0, "unknown": 0, "negative_rejected": 0,
              "false_positive": 0}
    groups: dict[str, dict[str, int]] = {}
    times = []
    for episode, mask, expected in samples:
        start = time.perf_counter()
        result = read_masked_number(mask, templates, min_score=min_score, min_margin=min_margin)
        times.append((time.perf_counter() - start) * 1000)
        if expected is None:
            outcome = "negative_rejected" if result.value is None else "false_positive"
        else:
            outcome = ("unknown" if result.value is None else
                       "correct" if result.value == expected else "wrong")
        counts[outcome] += 1
        group = groups.setdefault(episode, dict.fromkeys(counts, 0))
        group[outcome] += 1
    return {"counts": counts, "episodes": groups,
            "p50_ms": float(np.percentile(times, 50)) if times else None,
            "p95_ms": float(np.percentile(times, 95)) if times else None}
