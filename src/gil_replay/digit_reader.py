"""Profile-based digit matching with explicit ambiguity and abstention."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DigitReading:
    digit: int | None
    score: float
    margin: float
    reason: str | None


def match_digit(sample: np.ndarray, templates: Mapping[int, Sequence[np.ndarray]], *,
                min_score: float, min_margin: float) -> DigitReading:
    """Compare compatible glyphs; scores are correlations, not probabilities."""
    return match_digit_variants([sample], templates, min_score=min_score, min_margin=min_margin)


def match_digit_variants(samples: Sequence[np.ndarray], templates: Mapping[int, Sequence[np.ndarray]], *,
                         min_score: float, min_margin: float) -> DigitReading:
    """Compare small localization offsets against the same calibrated glyphs."""
    scores = []
    usable = [sample for sample in samples if sample.ndim == 2 and sample.size
              and float(sample.std()) >= 1e-6]
    if not usable:
        return DigitReading(None, 0, 0, "empty_or_flat")
    for digit, refs in templates.items():
        if not 0 <= digit <= 9:
            raise ValueError("Template key must be a digit")
        valid_refs = [ref.astype(np.float32, copy=False) for ref in refs
                      if ref.size and float(ref.std()) >= 1e-6]
        pairs = [(sample, ref) for sample in usable for ref in valid_refs
                 if ref.shape == sample.shape]
        if pairs:
            score = max(float(cv2.matchTemplate(sample.astype(np.float32, copy=False),
                                                ref.astype(np.float32, copy=False),
                                                cv2.TM_CCOEFF_NORMED)[0, 0]) for sample, ref in pairs)
            scores.append((score, digit))
    scores.sort(reverse=True)
    if len(scores) < 2:
        return DigitReading(None, scores[0][0] if scores else 0, 0, "insufficient_templates")
    score, digit = scores[0]
    margin = score - scores[1][0]
    reason = "low_score" if score < min_score else "ambiguous" if margin < min_margin else None
    return DigitReading(digit if reason is None else None, score, margin, reason)


def read_digits(samples: Sequence[np.ndarray], templates: Mapping[int, Sequence[np.ndarray]], *,
                min_score: float, min_margin: float) -> int | None:
    """Assemble independently localized digits, including unseen combinations."""
    readings = [match_digit(sample, templates, min_score=min_score, min_margin=min_margin)
                for sample in samples]
    if not readings or any(reading.digit is None for reading in readings):
        return None
    return int("".join(str(reading.digit) for reading in readings))
