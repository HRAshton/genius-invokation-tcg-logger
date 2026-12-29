from __future__ import annotations

import hashlib
import subprocess
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .media import probe_video, require_media_tools


@dataclass(frozen=True)
class TemplateSpec:
    label: str
    filename: str
    bounds: tuple[float, float, float, float]
    threshold: float


TEMPLATE_SPECS = (
    TemplateSpec("starting_hand", "starting_hand.png", (0.25, 0.08, 0.75, 0.28), 0.69),
    TemplateSpec("reroll", "reroll.png", (0.25, 0.04, 0.75, 0.24), 0.73),
    TemplateSpec("roll_result", "roll_result.png", (0.25, 0.04, 0.75, 0.24), 0.73),
    TemplateSpec("action_phase", "action_phase.png", (0.25, 0.46, 0.75, 0.54), 0.78),
    TemplateSpec("end_phase", "end_phase.png", (0.10, 0.945, 0.25, 0.995), 0.86),
    TemplateSpec("victory", "victory.png", (0.30, 0.35, 0.70, 0.75), 0.68),
)

# Common centered crops (16:9 extraction, broadcast zoom, mobile layouts).
# Values describe how much canonical coordinates were magnified in X and Y.
CROP_HYPOTHESES = (
    (1.15, 1.00),
    (1.20, 1.00),
    (1.25, 1.00),
    (4 / 3, 10 / 9),
    (1.40, 1.15),
    (1.50, 1.20),
)


def _crop(frame: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bounds
    return frame[
        max(0, round(y1 * height)) : min(height, round(y2 * height)),
        max(0, round(x1 * width)) : min(width, round(x2 * width)),
    ]


def _zoomed_bounds(
    bounds: tuple[float, float, float, float], zoom: tuple[float, float]
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = bounds
    zoom_x, zoom_y = zoom
    return (
        max(0.0, 0.5 + (x1 - 0.5) * zoom_x),
        max(0.0, 0.5 + (y1 - 0.5) * zoom_y),
        min(1.0, 0.5 + (x2 - 0.5) * zoom_x),
        min(1.0, 0.5 + (y2 - 0.5) * zoom_y),
    )


def unzoom_to_reference(frame: np.ndarray, zoom: tuple[float, float]) -> np.ndarray:
    """Place a centered crop back into its canonical coordinate canvas."""
    zoom_x, zoom_y = zoom
    if abs(zoom_x - 1.0) < 1e-6 and abs(zoom_y - 1.0) < 1e-6:
        return frame
    height, width = frame.shape[:2]
    destination_width = max(1, min(width, round(width / zoom_x)))
    destination_height = max(1, min(height, round(height / zoom_y)))
    left = (width - destination_width) // 2
    top = (height - destination_height) // 2
    result = np.zeros_like(frame)
    result[top : top + destination_height, left : left + destination_width] = np.asarray(
        Image.fromarray(frame).resize(
            (destination_width, destination_height), Image.Resampling.BILINEAR
        )
    )
    return result


def _descriptor(image: np.ndarray, size: tuple[int, int] = (160, 48)) -> np.ndarray:
    # Cropped RGB arrays are usually strided. Passing them to Pillow first
    # copies the full RGB crop; OpenCV converts directly into a compact gray
    # buffer. Keep Pillow's antialiased resize for the existing descriptors.
    if not image.size:
        return np.zeros(size[0] * size[1], dtype=np.float32)
    grayscale = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = Image.fromarray(grayscale).resize(size, Image.Resampling.BILINEAR)
    values = np.asarray(gray, dtype=np.float32) / 255.0
    gradient_x = np.diff(values, axis=1, prepend=values[:, :1])
    gradient_y = np.diff(values, axis=0, prepend=values[:1, :])
    edges = np.sqrt(gradient_x * gradient_x + gradient_y * gradient_y)
    vector = edges.reshape(-1)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


def _similarity(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(left, right))


def detect_reward_victory(frame: np.ndarray) -> float:
    """Detect the NPC challenge reward layout without reading localized text."""
    hsv = np.asarray(Image.fromarray(frame).convert("HSV"))
    hue, saturation, value = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    height, width = value.shape
    title = (
        slice(round(0.08 * height), round(0.27 * height)),
        slice(round(0.35 * width), round(0.65 * width)),
    )
    objectives = (
        slice(round(0.32 * height), round(0.60 * height)),
        slice(round(0.24 * width), round(0.76 * width)),
    )
    checks = (
        slice(round(0.32 * height), round(0.60 * height)),
        slice(round(0.68 * width), round(0.76 * width)),
    )
    white_title_ratio = float(((saturation[title] < 55) & (value[title] > 180)).mean())
    warm_objectives = (
        (hue[objectives] >= 10)
        & (hue[objectives] <= 38)
        & (saturation[objectives] > 45)
        & (value[objectives] > 65)
    )
    warm_ratio = float(warm_objectives.mean())
    long_row_ratio = float((warm_objectives.mean(axis=1) > 0.55).mean())
    green_check_ratio = float(
        (
            (hue[checks] >= 45)
            & (hue[checks] <= 115)
            & (saturation[checks] > 65)
            & (value[checks] > 90)
        ).mean()
    )
    median_value = float(np.median(value))

    title_score = min(1.0, max(0.0, (white_title_ratio - 0.015) / 0.035))
    objective_score = min(1.0, max(0.0, (warm_ratio - 0.30) / 0.30))
    row_score = min(1.0, max(0.0, (long_row_ratio - 0.35) / 0.35))
    check_score = min(1.0, green_check_ratio / 0.012)
    dark_score = min(1.0, max(0.0, (105.0 - median_value) / 55.0))
    score = (
        0.22 * title_score
        + 0.28 * objective_score
        + 0.24 * row_score
        + 0.18 * check_score
        + 0.08 * dark_score
    )
    # Requiring every structural family prevents ordinary brown menus, round
    # banners and character details from becoming false victories.
    if (
        white_title_ratio < 0.025
        or warm_ratio < 0.42
        or long_row_ratio < 0.48
        or green_check_ratio < 0.004
        or median_value > 100
    ):
        return 0.0
    return round(float(score), 6)


def _scaled_height(source_width: int, source_height: int, target_width: int) -> int:
    raw = source_height * target_width / source_width
    return max(2, int(round(raw / 2.0) * 2))


def iter_video_frames(
    video: Path, fps: float = 4.0, width: int = 960
) -> Iterator[tuple[int, np.ndarray]]:
    require_media_tools()
    metadata = probe_video(video)
    height = _scaled_height(metadata["width"], metadata["height"], width)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-vf",
        f"fps={fps},scale={width}:-2",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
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
    finally:
        process.stdout.close()
        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(f"ffmpeg frame stream failed with status {return_code}")


class PhaseTemplateDetector:
    def __init__(self, template_directory: Path | None = None):
        directory = template_directory or Path(__file__).parent / "assets" / "templates"
        self.templates: dict[str, tuple[TemplateSpec, np.ndarray]] = {}
        for spec in TEMPLATE_SPECS:
            image = np.asarray(Image.open(directory / spec.filename).convert("RGB"))
            self.templates[spec.label] = (spec, _descriptor(image))

    def scores(self, frame: np.ndarray) -> dict[str, float]:
        descriptors: dict[tuple[float, float, float, float], np.ndarray] = {}
        scores = {}
        for label, (spec, template) in self.templates.items():
            if spec.bounds not in descriptors:
                descriptors[spec.bounds] = _descriptor(_crop(frame, spec.bounds))
            scores[label] = _similarity(descriptors[spec.bounds], template)
        return scores

    def detect(self, frame: np.ndarray) -> tuple[str | None, float, dict[str, float]]:
        scores = self.scores(frame)
        label, score = max(scores.items(), key=lambda item: item[1])
        threshold = self.templates[label][0].threshold
        return (label if score >= threshold else None, score, scores)

    def detect_centered_crop(
        self, frame: np.ndarray
    ) -> tuple[str | None, float, tuple[float, float] | None]:
        """Try a small set of crop geometries until one phase is reliable."""
        best_label: str | None = None
        best_score = 0.0
        best_zoom: tuple[float, float] | None = None
        for zoom in CROP_HYPOTHESES:
            descriptors: dict[tuple[float, float, float, float], np.ndarray] = {}
            for label, (spec, template) in self.templates.items():
                bounds = _zoomed_bounds(spec.bounds, zoom)
                if bounds not in descriptors:
                    descriptors[bounds] = _descriptor(_crop(frame, bounds))
                candidate = descriptors[bounds]
                score = _similarity(candidate, template)
                if score > best_score:
                    best_label, best_score, best_zoom = label, score, zoom
        if best_label is None or best_zoom is None:
            return None, best_score, None
        threshold = self.templates[best_label][0].threshold
        return (best_label if best_score >= threshold else None, best_score, best_zoom)


CARD_CENTERS = (0.22, 0.36, 0.50, 0.64, 0.78)


def detect_mulligan(frame: np.ndarray) -> dict[str, Any]:
    height, width = frame.shape[:2]
    selected: list[int] = []
    fingerprints: list[str] = []
    red_ratios: list[float] = []
    for index, center in enumerate(CARD_CENTERS):
        x1, x2 = int((center - 0.055) * width), int((center + 0.055) * width)
        y1, y2 = int(0.29 * height), int(0.70 * height)
        card = frame[y1:y2, x1:x2]
        red = (
            (card[:, :, 0] > 145)
            & (card[:, :, 0] > card[:, :, 1] * 1.28)
            & (card[:, :, 0] > card[:, :, 2] * 1.18)
        )
        ratio = float(red.mean())
        red_ratios.append(round(ratio, 6))
        if ratio > 0.15:
            selected.append(index)
        art = Image.fromarray(card).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        values = np.asarray(art)
        bits = values[:, 1:] > values[:, :-1]
        packed = np.packbits(bits.reshape(-1)).tobytes()
        fingerprints.append(hashlib.sha256(packed).hexdigest()[:16])
    return {
        "selected_positions": selected,
        "card_fingerprints": fingerprints,
        "red_ratios": red_ratios,
    }


DICE_CENTERS = (
    (0.344, 0.400),
    (0.444, 0.400),
    (0.544, 0.400),
    (0.644, 0.400),
    (0.344, 0.590),
    (0.444, 0.590),
    (0.544, 0.590),
    (0.644, 0.590),
)

# Character cards leave long, nearly continuous vertical edges in the field
# view. The full-screen roll UI covers these six regions, which makes this a
# cheap structural rejection for field frames whose dice-like colors happen
# to align with the roll-screen slots.
FIELD_CHARACTER_REGIONS = (
    (0.345, 0.13, 0.435, 0.46),
    (0.445, 0.13, 0.535, 0.46),
    (0.545, 0.13, 0.635, 0.46),
    (0.345, 0.56, 0.435, 0.93),
    (0.445, 0.54, 0.535, 0.91),
    (0.545, 0.56, 0.635, 0.89),
)


def _classify_die(crop: np.ndarray) -> tuple[str, float]:
    median_hue, median_saturation, median_value = _median_hsv(crop)

    if median_hue < 24 or median_hue >= 235:
        label, center_hue = "pyro", 16
    elif median_hue < 45:
        label, center_hue = "geo", 30
    elif median_hue < 85:
        label, center_hue = "dendro", 65
    elif median_hue < 118:
        label, center_hue = "anemo", 104
    elif median_hue < 146:
        label, center_hue = "cryo", 132
    elif median_hue < 176:
        label, center_hue = "hydro", 162
    else:
        label, center_hue = "electro", 200

    if median_saturation < 110 and not (118 <= median_hue < 176):
        return "omni", round(min(0.95, (110 - median_saturation) / 55 + 0.62), 4)

    confidence = max(0.4, 1.0 - abs(median_hue - center_hue) / 55.0)
    if median_value < 70:
        confidence *= 0.7
    if label == "electro" and median_saturation < 145:
        return "omni", round(min(0.95, (145 - median_saturation) / 60 + 0.55), 4)
    return label, round(confidence, 4)


def _median_hsv(crop: np.ndarray) -> tuple[float, float, float]:
    hsv = np.asarray(Image.fromarray(crop).convert("HSV"))
    height, width = hsv.shape[:2]
    center = hsv[
        int(height * 0.32) : int(height * 0.68),
        int(width * 0.32) : int(width * 0.68),
    ]
    return (
        float(np.median(center[:, :, 0])),
        float(np.median(center[:, :, 1])),
        float(np.median(center[:, :, 2])),
    )


def _face_counts(faces: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for face in faces:
        counts[face] = counts.get(face, 0) + 1
    return dict(sorted(counts.items()))


def detect_dice(frame: np.ndarray, include_selection: bool = False) -> dict[str, Any]:
    height, width = frame.shape[:2]
    faces: list[str] = []
    confidences: list[float] = []
    selected: list[int] = []
    bright_fractions: list[float] = []
    measurements: list[dict[str, float]] = []
    for index, (x, y) in enumerate(DICE_CENTERS):
        crop = frame[
            int((y - 0.065) * height) : int((y + 0.065) * height),
            int((x - 0.040) * width) : int((x + 0.040) * width),
        ]
        face_crop = frame[
            int((y - 0.025) * height) : int((y + 0.025) * height),
            int((x - 0.020) * width) : int((x + 0.020) * width),
        ]
        label, confidence = _classify_die(face_crop)
        hue, saturation, value = _median_hsv(face_crop)
        faces.append(label)
        confidences.append(confidence)
        measurements.append(
            {
                "hue": round(hue, 3),
                "saturation": round(saturation, 3),
                "value": round(value, 3),
            }
        )
        value_channel = np.asarray(Image.fromarray(crop).convert("HSV"))[:, :, 2]
        outer_mask = np.ones(value_channel.shape, dtype=bool)
        outer_mask[
            int(value_channel.shape[0] * 0.28) : int(value_channel.shape[0] * 0.72),
            int(value_channel.shape[1] * 0.28) : int(value_channel.shape[1] * 0.72),
        ] = False
        bright_fraction = float((value_channel[outer_mask] > 210).mean())
        bright_fractions.append(round(bright_fraction, 6))
        # A selected die has a thin gold outline.  The previous 0.12 threshold
        # only caught the short confirmation flash and missed stable outlines
        # in the new fixtures; 0.065 separates those outlines from unselected
        # dice across the recorded screens.
        if include_selection and bright_fraction > 0.065:
            selected.append(index)
    return {
        "faces": faces,
        "counts": _face_counts(faces),
        "total": len(faces),
        "face_confidences": confidences,
        "face_measurements": measurements,
        "selected_positions": selected,
        "bright_fractions": bright_fractions,
    }


FIELD_DICE_X = 0.933
FIELD_DICE_FIRST_Y = 0.216
FIELD_DICE_STEP_Y = 0.054


def _classify_field_die(hue: float, saturation: float) -> tuple[str, float]:
    """Classify the small action-field icons with field-specific thresholds.

    The roll-screen electro-to-omni bloom correction cannot be reused here:
    genuine electro icons in the narrow field tray have lower saturation.
    """
    if hue < 50 and saturation < 105:
        return "omni", round(min(0.97, 0.68 + (105 - saturation) / 180), 4)
    if hue < 24 or hue >= 235:
        label, center_hue = "pyro", 16.0
    elif hue < 45:
        label, center_hue = "geo", 30.0
    elif hue < 85:
        label, center_hue = "dendro", 65.0
    elif hue < 126:
        label, center_hue = "anemo", 104.0
    elif hue < 146:
        label, center_hue = "cryo", 132.0
    elif hue < 176:
        label, center_hue = "hydro", 162.0
    else:
        label, center_hue = "electro", 200.0
    return label, round(max(0.45, 1.0 - abs(hue - center_hue) / 60.0), 4)


def detect_field_dice(frame: np.ndarray) -> dict[str, Any]:
    """Read the observer's visible dice tray on the main TCG field.

    Slots are returned top-to-bottom. Empty slots are retained in
    ``slot_measurements`` so reports can audit both the total and each color
    decision without localized text recognition.
    """
    height, width = frame.shape[:2]
    hsv_frame = np.asarray(Image.fromarray(frame).convert("HSV"))
    counter = hsv_frame[
        int(0.120 * height) : int(0.190 * height),
        int(0.911 * width) : int(0.955 * width),
    ]
    counter_gold_ratio = float(
        (
            (counter[:, :, 0] >= 15)
            & (counter[:, :, 0] <= 45)
            & (counter[:, :, 1] > 70)
            & (counter[:, :, 2] > 120)
        ).mean()
    )
    faces: list[str] = []
    confidences: list[float] = []
    slots: list[dict[str, Any]] = []
    for index in range(8):
        x = FIELD_DICE_X
        y = FIELD_DICE_FIRST_Y + FIELD_DICE_STEP_Y * index
        crop = frame[
            max(0, int((y - 0.012) * height)) : min(height, int((y + 0.012) * height)),
            max(0, int((x - 0.008) * width)) : min(width, int((x + 0.008) * width)),
        ]
        hue, saturation, value = _median_hsv(crop)
        visible = value >= 150.0
        slot: dict[str, Any] = {
            "position": index,
            "visible": visible,
            "hue": round(hue, 3),
            "saturation": round(saturation, 3),
            "value": round(value, 3),
        }
        if visible:
            face, confidence = _classify_field_die(hue, saturation)
            faces.append(face)
            confidences.append(confidence)
            slot.update({"face": face, "confidence": confidence})
        slots.append(slot)
    visible_positions = [slot["position"] for slot in slots if slot["visible"]]
    contiguous = visible_positions == list(range(len(visible_positions)))
    valid_layout = counter_gold_ratio >= 0.30 and contiguous
    return {
        "source": "action_field",
        "faces": faces,
        "counts": _face_counts(faces),
        "total": len(faces),
        "face_confidences": confidences,
        "slot_measurements": slots,
        "counter_gold_ratio": round(counter_gold_ratio, 6),
        "valid_layout": valid_layout,
        "region": [0.919, 0.195, 0.947, 0.615],
    }


def detect_card_candidates(frame: np.ndarray) -> dict[str, Any]:
    height, width = frame.shape[:2]
    candidates: list[float] = []
    for center in CARD_CENTERS:
        x1, x2 = int((center - 0.055) * width), int((center + 0.055) * width)
        y1, y2 = int(0.15 * height), int(0.85 * height)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            candidates.append(0.0)
            continue

        gray = np.asarray(Image.fromarray(crop).convert("L"), dtype=np.float32)
        if gray.size == 0:
            candidates.append(0.0)
            continue

        bands = np.array_split(gray, 3, axis=0)
        band_variance = float(np.mean([np.var(band) for band in bands]))
        contrast = float(np.std(gray))
        grad_x = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        grad_y = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        edge_density = float((np.sqrt(grad_x * grad_x + grad_y * grad_y) > 22.0).mean())

        if contrast < 7.0 and edge_density < 0.015:
            candidates.append(0.0)
            continue

        score = min(
            1.0, band_variance / 1600.0 * 0.45 + contrast / 60.0 * 0.35 + edge_density / 0.25 * 0.20
        )
        candidates.append(round(score, 4))
    return {"card_candidates": candidates}


def detect_language_neutral_phase(frame: np.ndarray) -> tuple[str | None, float]:
    """Recognize localized roll screens and action banners by UI geometry."""
    hsv = np.asarray(Image.fromarray(frame).convert("HSV"))
    height, width = frame.shape[:2]
    die_slots = 0
    for x, y in DICE_CENTERS:
        die = hsv[
            int((y - 0.065) * height) : int((y + 0.065) * height),
            int((x - 0.040) * width) : int((x + 0.040) * width),
        ]
        face = hsv[
            int((y - 0.025) * height) : int((y + 0.025) * height),
            int((x - 0.020) * width) : int((x + 0.020) * width),
        ]
        gold = (
            (die[:, :, 0] >= 10) & (die[:, :, 0] <= 45) & (die[:, :, 1] > 70) & (die[:, :, 2] > 100)
        )
        colorful_face = (face[:, :, 1] > 100) & (face[:, :, 2] > 100)
        if float(gold.mean()) >= 0.055 and float(colorful_face.mean()) >= 0.15:
            die_slots += 1
    visible_character_cards = 0
    if die_slots >= 5:
        gray = np.asarray(Image.fromarray(frame).convert("L"), dtype=np.int16)
        for x1, y1, x2, y2 in FIELD_CHARACTER_REGIONS:
            region = gray[
                round(y1 * height) : round(y2 * height),
                round(x1 * width) : round(x2 * width),
            ]
            horizontal_edges = np.abs(np.diff(region, axis=1)) > 25
            max_vertical_continuity = float(horizontal_edges.mean(axis=0).max())
            if max_vertical_continuity > 0.35:
                visible_character_cards += 1
    if die_slots >= 5 and visible_character_cards < 3:
        button = hsv[
            round(0.78 * height) : round(0.90 * height),
            round(0.38 * width) : round(0.62 * width),
        ]
        pale_button_ratio = float(((button[:, :, 1] < 70) & (button[:, :, 2] > 150)).mean())
        label = "reroll" if pale_button_ratio >= 0.12 else "roll_result"
        return label, round(min(0.82, 0.74 + 0.02 * (die_slots - 5)), 6)

    banner = hsv[
        round(0.44 * height) : round(0.56 * height),
        round(0.08 * width) : round(0.92 * width),
    ]
    warm = (banner[:, :, 0] <= 45) & (banner[:, :, 1] >= 30) & (banner[:, :, 2] >= 70)
    pale = (banner[:, :, 1] < 75) & (banner[:, :, 2] > 150)
    teal = (
        (banner[:, :, 0] >= 82)
        & (banner[:, :, 0] <= 145)
        & (banner[:, :, 1] >= 28)
        & (banner[:, :, 2] >= 42)
    )
    if (
        float(warm.mean()) >= 0.25
        and float(warm.mean(axis=1).max()) >= 0.55
        and float(pale.mean()) >= 0.10
        and float(teal.mean()) >= 0.35
    ):
        return "localized_phase_banner", 0.79
    return None, 0.0


def _resolve_hand_consensus(
    sources: list[dict[str, Any]],
    base_cards: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach an identity only when one slot agrees across stable frames."""
    result = [dict(card) for card in base_cards]
    by_slot = {int(card.get("slot", -1)): card for card in result}
    for slot, output_card in by_slot.items():
        candidates: list[dict[str, Any]] = []
        for source in sources:
            cards = source.get("details", {}).get("hand_cards", [])
            card = next(
                (item for item in cards if int(item.get("slot", -1)) == slot),
                None,
            )
            if card and card.get("candidates"):
                candidates.append(dict(card["candidates"][0]))
        if len(candidates) < 2:
            continue
        counts = Counter(str(candidate["entity_id"]) for candidate in candidates)
        best_id, best_count = counts.most_common(1)[0]
        second_count = counts.most_common(2)[1][1] if len(counts) > 1 else 0
        matching = [candidate for candidate in candidates if str(candidate["entity_id"]) == best_id]
        average_confidence = sum(
            float(candidate.get("confidence", 0.0)) for candidate in matching
        ) / len(matching)
        if (
            best_count < 2
            or best_count <= second_count
            or best_count / len(candidates) < 0.60
            or average_confidence < 0.77
        ):
            continue
        exemplar = matching[-1]
        output_card["match"] = {
            "entity_id": best_id,
            "entity_kind": str(exemplar["entity_kind"]),
            "name_en": str(exemplar["name_en"]),
            "distance": round((1.0 - average_confidence) * 64),
            "confidence": round(average_confidence, 6),
            "catalog_revision": str(exemplar.get("catalog_revision", "")),
            "resolution": "temporal_hand_consensus",
            "samples": best_count,
        }
    return result


def aggregate_detections(
    detections: list[dict[str, Any]], max_gap_ms: int = 750
) -> list[dict[str, Any]]:
    if not detections:
        return []
    segments: list[list[dict[str, Any]]] = [[detections[0]]]
    for detection in detections[1:]:
        previous = segments[-1][-1]
        if (
            detection["label"] == previous["label"]
            and detection["at_ms"] - previous["at_ms"] <= max_gap_ms
        ):
            segments[-1].append(detection)
        else:
            segments.append([detection])
    result: list[dict[str, Any]] = []
    for segment in segments:
        best = max(segment, key=lambda item: item["score"])
        if best["label"] == "starting_hand":
            selection_source = max(
                segment,
                key=lambda item: (
                    len(item.get("details", {}).get("selected_positions", [])),
                    item["score"],
                ),
            )
            hand_sources = [item for item in segment if item.get("details", {}).get("hand_cards")]
            best = dict(selection_source)
            best["details"] = dict(selection_source.get("details", {}))
            if hand_sources:
                initial_source = hand_sources[0]
                final_source = hand_sources[-1]
                initial_cards = _resolve_hand_consensus(
                    hand_sources,
                    list(initial_source["details"]["hand_cards"]),
                )
                final_cards = _resolve_hand_consensus(
                    hand_sources,
                    list(final_source["details"]["hand_cards"]),
                )
                best["details"].update(
                    {
                        "initial_hand_cards": initial_cards,
                        "initial_hand_at_ms": int(initial_source["at_ms"]),
                        "final_hand_cards": final_cards,
                        "final_hand_at_ms": int(final_source["at_ms"]),
                    }
                )
                if "_initial_hand_proof_frame" in initial_source:
                    best["_initial_hand_proof_frame"] = initial_source["_initial_hand_proof_frame"]
                if "_final_hand_proof_frame" in final_source:
                    best["_final_hand_proof_frame"] = final_source["_final_hand_proof_frame"]
        elif best["label"] == "reroll":
            face_source = min(
                segment,
                key=lambda item: (
                    sum(item.get("details", {}).get("bright_fractions", [])),
                    -item["score"],
                ),
            )
            selection_source = max(
                segment,
                key=lambda item: (
                    len(item.get("details", {}).get("selected_positions", [])),
                    sum(item.get("details", {}).get("bright_fractions", [])),
                    item["score"],
                ),
            )
            best = dict(best)
            best["details"] = dict(face_source["details"])
            best["details"]["selected_positions"] = selection_source["details"][
                "selected_positions"
            ]
            best["at_ms"] = selection_source["at_ms"]
            if "_proof_frame" in selection_source:
                best["_proof_frame"] = selection_source["_proof_frame"]
        result.append(
            {
                **best,
                "start_ms": segment[0]["at_ms"],
                "end_ms": segment[-1]["at_ms"],
                "samples": len(segment),
            }
        )
    return result


def scan_video(video: Path, fps: float = 4.0) -> dict[str, Any]:
    detector = PhaseTemplateDetector()
    detections: list[dict[str, Any]] = []
    score_maxima = {spec.label: {"score": 0.0, "at_ms": 0} for spec in TEMPLATE_SPECS}
    for at_ms, frame in iter_video_frames(video, fps=fps):
        label, score, scores = detector.detect(frame)
        for candidate, candidate_score in scores.items():
            if candidate_score > score_maxima[candidate]["score"]:
                score_maxima[candidate] = {"score": round(candidate_score, 6), "at_ms": at_ms}
        if label is None:
            continue
        item: dict[str, Any] = {"label": label, "score": round(score, 6), "at_ms": at_ms}
        if label == "starting_hand":
            item["details"] = detect_mulligan(frame)
        elif label in {"reroll", "roll_result"}:
            item["details"] = detect_dice(frame, include_selection=label == "reroll")
        elif label == "action_phase":
            item["details"] = detect_card_candidates(frame)
        detections.append(item)
    return {"fps": fps, "segments": aggregate_detections(detections), "score_maxima": score_maxima}
