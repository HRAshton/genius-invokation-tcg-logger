from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage


@dataclass(frozen=True)
class PresenceResult:
    score: float
    viewport: tuple[int, int, int, int] | None
    teal_ratio: float
    border_ratio: float


def active_content_bounds(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return the non-black content rectangle used by layout normalization."""
    lit = np.max(frame, axis=2) > 10
    active_rows = np.flatnonzero(lit.mean(axis=1) > 0.05)
    active_columns = np.flatnonzero(lit.mean(axis=0) > 0.05)
    if not len(active_rows) or not len(active_columns):
        return None
    return (
        int(active_columns[0]),
        int(active_rows[0]),
        int(active_columns[-1]) + 1,
        int(active_rows[-1]) + 1,
    )


def uses_tall_layout(
    frame: np.ndarray,
    *,
    reference_aspect: float = 960 / 444,
    content_bounds: tuple[int, int, int, int] | None = None,
) -> bool:
    """Return whether visible game content uses the taller desktop layout.

    Letterboxed reference captures keep the same UI coordinates after their
    black bars are removed. Full-height desktop captures reposition field
    cards even when both inputs are ultimately resized to the same analysis
    canvas, so recognition must select the corresponding bounded geometry.
    """
    bounds = content_bounds or active_content_bounds(frame)
    if bounds is None:
        return False
    x1, y1, x2, y2 = bounds
    active_width = x2 - x1
    active_height = y2 - y1
    active_area_ratio = (active_width * active_height) / (frame.shape[0] * frame.shape[1])
    active_aspect = active_width / max(1, active_height)
    return active_area_ratio >= 0.75 and active_aspect < reference_aspect * 0.94


def detect_tcg_presence(frame: np.ndarray) -> PresenceResult:
    """Find the teal TCG board at any position/scale in a stream frame."""
    original_height, original_width = frame.shape[:2]
    analysis_width = min(original_width, 320)
    analysis_height = max(1, round(original_height * analysis_width / original_width))
    if analysis_width != original_width:
        analysis_frame = np.asarray(
            Image.fromarray(frame).resize(
                (analysis_width, analysis_height), Image.Resampling.BILINEAR
            )
        )
    else:
        analysis_frame = frame
    hsv = np.asarray(Image.fromarray(analysis_frame).convert("HSV"))
    hue, saturation, value = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    teal = (
        (hue >= 82)
        & (hue <= 145)
        & (saturation >= 28)
        & (saturation <= 205)
        & (value >= 42)
        & (value <= 225)
    )
    cleaned = ndimage.binary_closing(teal, structure=np.ones((5, 5), dtype=bool))
    cleaned = ndimage.binary_opening(cleaned, structure=np.ones((3, 3), dtype=bool))
    labels, count = ndimage.label(cleaned)
    if count == 0:
        return PresenceResult(0.0, None, 0.0, 0.0)

    sizes = np.bincount(labels.reshape(-1))
    sizes[0] = 0
    label_id = int(np.argmax(sizes))
    component = labels == label_id
    ys, xs = np.nonzero(component)
    if not len(xs):
        return PresenceResult(0.0, None, 0.0, 0.0)

    height, width = analysis_frame.shape[:2]
    component_ratio = float(component.mean())
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    pad_x = round((x2 - x1) * 0.08)
    pad_y = round((y2 - y1) * 0.10)
    x1, x2 = max(0, x1 - pad_x), min(width, x2 + pad_x)
    y1, y2 = max(0, y1 - pad_y), min(height, y2 + pad_y)

    brown_gold = ((hue <= 35) | (hue >= 240)) & (saturation >= 45) & (value >= 25) & (value <= 220)
    viewport_mask = np.zeros((height, width), dtype=bool)
    viewport_mask[y1:y2, x1:x2] = True
    border_ratio = float((brown_gold & viewport_mask).sum() / max(1, viewport_mask.sum()))

    teal_score = min(1.0, component_ratio / 0.36)
    border_score = min(1.0, border_ratio / 0.12)
    geometry_score = min(1.0, ((x2 - x1) * (y2 - y1) / (width * height)) / 0.55)
    score = 0.62 * teal_score + 0.23 * border_score + 0.15 * geometry_score
    if component_ratio < 0.08:
        score *= component_ratio / 0.08
    scale_x = original_width / width
    scale_y = original_height / height
    original_viewport = (
        max(0, round(x1 * scale_x)),
        max(0, round(y1 * scale_y)),
        min(original_width, round(x2 * scale_x)),
        min(original_height, round(y2 * scale_y)),
    )
    return PresenceResult(
        round(float(score), 6),
        original_viewport,
        round(component_ratio, 6),
        round(border_ratio, 6),
    )


def normalize_viewport(
    frame: np.ndarray,
    viewport: tuple[int, int, int, int] | None,
    *,
    target_aspect: float = 960 / 444,
    content_bounds: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    # Prefer an exact non-black content rectangle when a player/OBS has added
    # letterboxing.  It preserves the reference UI geometry better than the
    # deliberately fuzzy teal-component bounds.
    active_source: np.ndarray | None = None
    preserve_source_geometry = False
    bounds = content_bounds or active_content_bounds(frame)
    if bounds is not None:
        ax1, ay1, ax2, ay2 = bounds
        active_aspect = (ax2 - ax1) / max(1, ay2 - ay1)
        active_area_ratio = ((ax2 - ax1) * (ay2 - ay1)) / (frame.shape[0] * frame.shape[1])
        aspect_is_reference = abs(active_aspect / target_aspect - 1.0) <= 0.06
        if aspect_is_reference or active_area_ratio >= 0.75:
            active_source = frame[ay1:ay2, ax1:ax2]
            preserve_source_geometry = not aspect_is_reference and active_area_ratio >= 0.75

    if active_source is not None:
        source = active_source
    elif viewport is None:
        source = frame
    else:
        x1, y1, x2, y2 = viewport
        source = frame[y1:y2, x1:x2]
    # Letterboxing is common in OBS/browser-player captures.  The teal-board
    # component deliberately includes a little context, so fit it back to the
    # reference aspect before running fixed-position phase detectors.
    height, width = source.shape[:2]
    if height and width and not preserve_source_geometry:
        aspect = width / height
        if aspect < target_aspect:
            fitted_height = max(1, min(height, round(width / target_aspect)))
            offset = (height - fitted_height) // 2
            source = source[offset : offset + fitted_height]
        elif aspect > target_aspect:
            fitted_width = max(1, min(width, round(height * target_aspect)))
            offset = (width - fitted_width) // 2
            source = source[:, offset : offset + fitted_width]
    return np.asarray(Image.fromarray(source).resize((960, 444), Image.Resampling.BILINEAR))


def presence_as_dict(result: PresenceResult) -> dict[str, Any]:
    return {
        "score": result.score,
        "viewport": list(result.viewport) if result.viewport else None,
        "teal_ratio": result.teal_ratio,
        "border_ratio": result.border_ratio,
    }
