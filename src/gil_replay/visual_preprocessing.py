"""Local, non-mutating image features for calibrated recognition."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

Profile = Literal["color", "shape", "number"]


def gray_image(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def features(image: np.ndarray, profile: Profile) -> np.ndarray:
    """Keep color evidence for color-sensitive detectors; filter only derived ROIs."""
    if not image.size:
        raise ValueError("Empty ROI")
    if profile == "color":
        return image.copy()
    gray = gray_image(image).astype(np.float32)
    if profile == "shape":
        return cv2.Sobel(gray, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(gray, cv2.CV_32F, 0, 1) ** 2
    if profile == "number":
        return gray - cv2.GaussianBlur(gray, (5, 5), 1)
    raise ValueError(f"Unknown preprocessing profile: {profile}")


def number_candidates(image: np.ndarray) -> dict[str, np.ndarray]:
    """Experimental profiles for offline A/B evaluation, never applied globally."""
    gray = gray_image(image).astype(np.uint8, copy=False)
    if not gray.size:
        raise ValueError("Empty ROI")
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB) if image.ndim == 2 else image
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 2]
    return {
        "gray": gray.astype(np.float32),
        "highpass": features(gray, "number"),
        "clahe": cv2.createCLAHE(clipLimit=2, tileGridSize=(4, 4)).apply(gray).astype(np.float32),
        "top_hat": cv2.morphologyEx(gray, cv2.MORPH_TOPHAT,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(np.float32),
        "adaptive": cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 7, 2).astype(np.float32),
        "lab_l": features(lab, "number"),
        "hsv_v": features(hsv, "number"),
    }


@dataclass(frozen=True)
class RoiQuality:
    clipped: bool
    contrast: float
    sharpness: float
    saturated_fraction: float


def roi_quality(frame: np.ndarray, box: tuple[int, int, int, int]) -> RoiQuality:
    """Report quality evidence without inventing an acceptance probability."""
    x, y, w, h = box
    clipped = x < 0 or y < 0 or w <= 0 or h <= 0 or x+w > frame.shape[1] or y+h > frame.shape[0]
    roi = frame[max(0, y):max(0, y+h), max(0, x):max(0, x+w)]
    if not roi.size:
        return RoiQuality(True, 0, 0, 0)
    gray = gray_image(roi)
    return RoiQuality(clipped, float(gray.std()), float(cv2.Laplacian(gray, cv2.CV_32F).var()),
                      float(np.mean((gray <= 2) | (gray >= 253))))


class FrameFeatures:
    """A short-lived lazy ROI cache. Create one per frame."""

    def __init__(self, frame: np.ndarray):
        self.frame = frame
        self._cache: dict[tuple[tuple[int, int, int, int], Profile], np.ndarray] = {}

    def get(self, box: tuple[int, int, int, int], profile: Profile) -> np.ndarray:
        key = box, profile
        if key not in self._cache:
            x, y, w, h = box
            if x < 0 or y < 0 or w <= 0 or h <= 0 or x+w > self.frame.shape[1] or y+h > self.frame.shape[0]:
                raise ValueError("ROI outside frame")
            self._cache[key] = features(self.frame[y:y+h, x:x+w], profile)
        return self._cache[key]
