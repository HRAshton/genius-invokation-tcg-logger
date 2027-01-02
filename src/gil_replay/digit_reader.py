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


@dataclass(frozen=True)
class NumberReading:
    value: int | None
    score: float
    margin: float
    reason: str | None
    segments: tuple[tuple[int, int], ...] = ()


def _normalized_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    crop = mask[ys.min():ys.max()+1, xs.min():xs.max()+1]
    width, height = size
    scale = min((width-2) / crop.shape[1], (height-2) / crop.shape[0])
    w, h = max(1, round(crop.shape[1]*scale)), max(1, round(crop.shape[0]*scale))
    resized = cv2.resize((crop != 0).astype(np.uint8)*255, (w, h),
                         interpolation=cv2.INTER_AREA)
    result = np.zeros((height, width), dtype=np.uint8)
    x, y = (width-w)//2, (height-h)//2
    result[y:y+h, x:x+w] = resized
    return result


def read_masked_number(
    mask: np.ndarray, templates: Mapping[int, Sequence[np.ndarray]], *,
    min_score: float, min_margin: float, max_digits: int = 4,
) -> NumberReading:
    """Read a calibrated foreground mask, considering gaps and touching glyphs.

    The caller must establish ROI ownership and foreground polarity. Templates
    are individual foreground masks from the same font. Scores are shape
    correlations, not probabilities. Ambiguous segmentations abstain.
    """
    if mask.ndim != 2 or not mask.size or not 1 <= max_digits <= 6:
        raise ValueError("Expected a 2D mask and max_digits in 1..6")
    if not 0 <= min_score <= 1 or not 0 < min_margin <= 1:
        raise ValueError("Invalid recognition thresholds")
    binary = mask != 0
    if not binary.any():
        return NumberReading(None, 0, 0, "empty")
    ys, xs = np.nonzero(binary)
    # A foreground touching the ROI boundary may be clipped.
    if xs.min() == 0 or xs.max() == mask.shape[1]-1 or ys.min() == 0 or ys.max() == mask.shape[0]-1:
        return NumberReading(None, 0, 0, "possibly_clipped")
    left, right = int(xs.min()), int(xs.max())+1
    height = int(ys.max()-ys.min()+1)
    normalized: dict[int, list[np.ndarray]] = {}
    for digit, refs in templates.items():
        if not 0 <= digit <= 9:
            raise ValueError("Template key must be a digit")
        for ref in refs:
            if ref.ndim != 2:
                raise ValueError("Digit templates must be 2D masks")
            glyph = _normalized_mask(ref, (24, 32))
            if glyph is not None:
                normalized.setdefault(digit, []).append(glyph)
    if len(normalized) < 2:
        return NumberReading(None, 0, 0, "insufficient_templates")

    # Consider cuts at gaps and projection minima, including touching glyphs.
    projection = binary[:, left:right].sum(axis=0)
    cuts = [left]
    for i in range(1, len(projection)):
        if (projection[i-1] == 0 or projection[i] == 0 or
                (projection[i] <= projection[i-1] and
                 projection[i] <= projection[min(i+1, len(projection)-1)])):
            cuts.append(left+i)
    cuts.append(right)
    if len(cuts) > 64:
        return NumberReading(None, 0, 0, "too_many_cuts")

    # Keep two distinct readings per endpoint and digit count. Scores are
    # averaged across glyphs; cutting through ink incurs an additional cost.
    paths: dict[tuple[int, int], list[tuple[float, str, tuple[tuple[int, int], ...]]]] = {
        (0, 0): [(0., "", ())]
    }
    for end in range(1, len(cuts)):
        for start in range(end):
            a, b = cuts[start], cuts[end]
            part = binary[:, a:b]
            py, px = np.nonzero(part)
            if not len(px):
                continue
            width = int(px.max()-px.min()+1)
            ph = int(py.max()-py.min()+1)
            if ph < height*.65 or width > height*1.25 or width < max(1, height*.08):
                continue
            sample = _normalized_mask(part, (24, 32))
            assert sample is not None
            scores = []
            for digit, refs in normalized.items():
                score = max(float(cv2.matchTemplate(sample, ref, cv2.TM_CCOEFF_NORMED)[0, 0])
                            for ref in refs)
                scores.append((score, digit))
            scores.sort(reverse=True)
            for count in range(1, max_digits+1):
                previous = paths.get((start, count-1), [])
                if not previous:
                    continue
                key = (end, count)
                options = paths.get(key, [])
                penalty = (float(projection[a-left-1]) / height * .05
                           if start and a < right else 0.)
                for total, prefix, segments in previous:
                    for score, digit in scores[:2]:
                        if not prefix and digit == 0 and end != len(cuts)-1:
                            continue
                        options.append((total+score-penalty, prefix+str(digit),
                                        (*segments, (a, b))))
                unique: dict[str, tuple[float, str, tuple[tuple[int, int], ...]]] = {}
                for option in sorted(options, key=lambda row: row[0], reverse=True):
                    unique.setdefault(option[1], option)
                paths[key] = list(unique.values())[:2]
    finals = [(total/count, text, segments)
              for count in range(1, max_digits+1)
              for total, text, segments in paths.get((len(cuts)-1, count), [])]
    if not finals:
        return NumberReading(None, 0, 0, "no_segmentation")
    finals.sort(key=lambda row: row[0], reverse=True)
    score, text, segments = finals[0]
    other = next((v for v, t, _ in finals[1:] if t != text), -1.)
    margin = score-other
    reason = "low_score" if score < min_score else "ambiguous" if margin < min_margin else None
    return NumberReading(int(text) if reason is None else None, score, margin, reason, segments)
