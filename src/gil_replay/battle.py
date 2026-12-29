from __future__ import annotations

import io
import re
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

BATTLE_PATTERN = re.compile(r"(\d+)\s*/\s*(\d+)")
# Only the right-aligned numeric suffix is used.  The localized word to its
# left is deliberately outside this region.
BATTLE_BOUNDS = (0.755, 0.018, 0.839, 0.153)
# The numeric suffix is right-aligned inside BATTLE_BOUNDS. Single-battle
# matches do not display it; the only visible states are therefore 1/2 and
# 2/2. Keeping this crop separate avoids depending on the localized word.
BATTLE_IMAGE_NUMBER_BOUNDS = (0.786, 0.039, 0.812, 0.071)


@dataclass(frozen=True)
class BattleCounterResult:
    index: int
    total: int
    confidence: float
    text: str
    method: str = "tesseract"


def parse_battle_counter(text: str) -> tuple[int, int] | None:
    compact = text.replace("|", "/")
    for match in BATTLE_PATTERN.finditer(compact):
        left, right = match.group(1), match.group(2)
        total = int(right)
        # A translated word ending can occasionally resemble a digit.  Prefer
        # the shortest valid numeric suffix immediately before the slash.
        for start in range(len(left)):
            index = int(left[start:])
            if 1 <= index <= total <= 2:
                return index, total
    return None


def _detect_two_battle_counter(canonical_frame: np.ndarray) -> BattleCounterResult | None:
    """Recognize the fixed 1/2 and 2/2 glyph geometry without OCR."""
    height, width = canonical_frame.shape[:2]
    x1, y1, x2, y2 = BATTLE_IMAGE_NUMBER_BOUNDS
    crop = canonical_frame[
        round(y1 * height) : round(y2 * height),
        round(x1 * width) : round(x2 * width),
    ]
    if crop.size == 0:
        return None

    hsv = np.asarray(Image.fromarray(crop).convert("HSV"))
    glyph = (hsv[:, :, 1] < 100) & (hsv[:, :, 2] > 140)
    minimum_column_ink = max(2, round(glyph.shape[0] * 0.12))
    columns = np.flatnonzero(glyph.sum(axis=0) >= minimum_column_ink)
    active_rows = int((glyph.sum(axis=1) >= 2).sum())
    if len(columns) == 0 or active_rows < round(glyph.shape[0] * 0.45):
        return None

    first_column = int(columns[0])
    last_column = int(columns[-1])
    span_ratio = (last_column - first_column + 1) / glyph.shape[1]
    first_ratio = first_column / glyph.shape[1]
    last_ratio = last_column / glyph.shape[1]
    ink_ratio = float(glyph.mean())

    # Both supported suffixes end at the same fixed right edge. The wider
    # leading glyph distinguishes 2/2 from the narrow, right-aligned 1/2.
    # These broad ranges tolerate antialiasing while rejecting menu text and
    # top-border highlights that cross the whole crop.
    if not (0.68 <= last_ratio <= 0.88 and ink_ratio >= 0.16):
        return None
    if span_ratio <= 0.68 and 0.10 <= first_ratio <= 0.28:
        index = 1
    elif span_ratio >= 0.72 and first_ratio <= 0.12:
        index = 2
    else:
        return None

    text = f"{index}/2"
    return BattleCounterResult(
        index=index,
        total=2,
        confidence=0.88,
        text=text,
        method="image_geometry",
    )


class BattleCounterDetector:
    """Read the optional top-right X/Y glyphs without recognizing UI words."""

    def __init__(self):
        self.executable = shutil.which("tesseract")

    @property
    def available(self) -> bool:
        return True

    @property
    def ocr_available(self) -> bool:
        return self.executable is not None

    def detect(self, canonical_frame: np.ndarray) -> BattleCounterResult | None:
        image_result = _detect_two_battle_counter(canonical_frame)
        if self.executable is None:
            return image_result
        height, width = canonical_frame.shape[:2]
        x1, y1, x2, y2 = BATTLE_BOUNDS
        crop = canonical_frame[
            round(y1 * height) : round(y2 * height),
            round(x1 * width) : round(x2 * width),
        ]
        hsv = np.asarray(Image.fromarray(crop).convert("HSV"))
        likely_text = (hsv[:, :, 1] < 100) & (hsv[:, :, 2] > 140)
        if float(likely_text.mean()) < 0.05:
            return image_result

        image = ImageOps.autocontrast(Image.fromarray(crop).convert("L"), cutoff=1)
        image = image.resize((image.width * 5, image.height * 5), Image.Resampling.LANCZOS)
        encoded = io.BytesIO()
        image.save(encoded, format="PNG")
        try:
            result = subprocess.run(
                [
                    self.executable,
                    "stdin",
                    "stdout",
                    "--psm",
                    "7",
                    "-c",
                    "tessedit_char_whitelist=0123456789/",
                ],
                input=encoded.getvalue(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=1.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return image_result
        text = result.stdout.decode("utf-8", errors="replace").strip()
        parsed = parse_battle_counter(text)
        if parsed is None:
            return image_result
        index, total = parsed
        return BattleCounterResult(
            index=index,
            total=total,
            confidence=0.94,
            text=text,
            method="tesseract",
        )
