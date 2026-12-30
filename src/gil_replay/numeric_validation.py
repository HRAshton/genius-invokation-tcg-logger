"""Offline numeric reference-layout regression report (UI-03d).

Resized/letterboxed cases are synthetic, not independent game recordings.
The report evaluates annotated numeric fields, not causal Replay events.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .battle import BattleCounterDetector
from .character_vision import observe_character_frame
from .presence import active_content_bounds, normalize_viewport, uses_tall_layout
from .vision import detect_field_dice

UNKNOWN = (None, None, None)
PROFILES = ("native", "640-wide", "1280-wide", "720p-letterbox", "1080p-letterbox")


@dataclass(frozen=True)
class NumericFixture:
    path: str
    locale: str
    expected: dict[str, int]
    player_capacities: tuple[int | None, ...] = UNKNOWN
    opponent_capacities: tuple[int | None, ...] = UNKNOWN


def _hp(side: str, values: tuple[int, ...]) -> dict[str, int]:
    return {f"{side}.hp.{slot}": value for slot, value in enumerate(values)}


FIXTURES = (
    NumericFixture("video_actions/7-before.png", "en", {
        **_hp("player", (10, 10, 10)), **_hp("opponent", (10, 10, 10)),
        "dice.total": 8,
    }),
    NumericFixture("phone-enemy-kenki-19.png", "ru", {
        **_hp("player", (6, 9, 11)), **_hp("opponent", (3, 19, 4)),
        "dice.total": 8,
    }),
    NumericFixture("video_actions/3-before.png", "en", {
        **_hp("player", (10, 8, 10)), "row.hp.0": 5,
        "dice.total": 8, "battle.index": 1, "battle.total": 2,
    }),
    NumericFixture("video_actions/5-85.png", "en", {
        **_hp("player", (7, 10, 10)), **_hp("opponent", (9, 10, 10)),
        "player.energy.0": 0, "player.energy.1": 1, "player.energy.2": 0,
        "opponent.energy.0": 0, "opponent.energy.1": 0, "opponent.energy.2": 1,
        "dice.total": 3,
    }, (2, 2, 2), (3, 3, 2)),
)


def render_profile(rgb: np.ndarray, profile: str) -> np.ndarray:
    """Preserve the reference geometry; no stretching into a tall layout."""
    if profile == "native":
        return rgb
    widths = {"640-wide": 640, "1280-wide": 1280,
              "720p-letterbox": 1280, "1080p-letterbox": 1920}
    if profile not in widths:
        raise ValueError(f"Unknown profile: {profile}")
    width = widths[profile]
    height = round(rgb.shape[0] * width / rgb.shape[1])
    resized = np.asarray(Image.fromarray(rgb).resize((width, height), Image.Resampling.LANCZOS))
    if profile.endswith("letterbox"):
        canvas_height = round(width * 9 / 16)
        if height > canvas_height:
            raise ValueError("Input cannot fit the reference letterbox")
        top = (canvas_height - height) // 2
        resized = np.pad(resized, ((top, canvas_height-height-top), (0, 0), (0, 0)))
    return resized


def read_numeric(frame: np.ndarray, fixture: NumericFixture) -> tuple[dict[str, int], bool]:
    bounds = active_content_bounds(frame)
    tall = uses_tall_layout(frame, content_bounds=bounds)
    canonical = normalize_viewport(frame, None, content_bounds=bounds)
    observed: dict[str, int] = {}
    if not tall:
        phone = cv2.resize(canonical, (772, 360), interpolation=cv2.INTER_AREA)
        facts, row = observe_character_frame(
            phone, capacities=fixture.player_capacities,
            opponent_capacities=fixture.opponent_capacities,
        )
        for fact in facts:
            if fact.field in {"hp", "energy"} and type(fact.value) is int:
                observed[f"{fact.side}.{fact.field}.{fact.slot}"] = fact.value
        if row is not None:
            for slot, hp in enumerate(row.hp):
                if hp is not None:
                    observed[f"row.hp.{slot}"] = hp
    dice = detect_field_dice(canonical)
    if dice["valid_layout"]:
        observed["dice.total"] = int(dice["total"])
    battle = BattleCounterDetector()
    battle.executable = None  # deterministic geometry-only path
    counter = battle.detect(canonical)
    if counter is not None:
        observed["battle.index"] = counter.index
        observed["battle.total"] = counter.total
    return observed, tall


def compare_numeric(expected: dict[str, int], observed: dict[str, int]) -> dict[str, Any]:
    """A missing reading is a miss; zero is a value, not a missing reading."""
    fields = {}
    counts = {"correct": 0, "wrong": 0, "missing": 0}
    for key, value in expected.items():
        actual = observed.get(key)
        status = "missing" if actual is None else "correct" if actual == value else "wrong"
        fields[key] = {"expected": value, "observed": actual, "status": status}
        counts[status] += 1
    return {
        "fields": fields, "counts": counts,
        "unlabelled": {key: value for key, value in observed.items() if key not in expected},
    }


def build_report(fixtures: Path) -> dict[str, Any]:
    rows = []
    groups: dict[str, dict[str, int]] = {}
    for fixture in FIXTURES:
        with Image.open(fixtures / fixture.path) as image:
            rgb = np.asarray(image.convert("RGB"))
        for profile in PROFILES:
            frame = render_profile(rgb, profile)
            observed, tall = read_numeric(frame, fixture)
            comparison = compare_numeric(fixture.expected, observed)
            group = groups.setdefault(f"{fixture.locale}/{profile}",
                                      {"correct": 0, "wrong": 0, "missing": 0})
            for key, count in comparison["counts"].items():
                group[key] += count
            rows.append({
                "fixture": fixture.path, "locale": fixture.locale, "profile": profile,
                "synthetic_transform": profile != "native",
                "size": [frame.shape[1], frame.shape[0]], "tall_layout": tall,
                **comparison,
            })
    return {
        "scope": "annotated_reference_numeric_regression_not_full_match_accuracy",
        "ocr": "disabled_geometry_only",
        "capacity_source": "fixture_annotations_not_inferred",
        "groups": groups, "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=Path("tests/fixtures"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.fixtures)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
