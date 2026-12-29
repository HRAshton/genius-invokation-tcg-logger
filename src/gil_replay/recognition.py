from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
from PIL import Image
from scipy.signal import find_peaks

from .visual_identity import CatalogVisualMatcher, difference_hash

CARD_PRESENTATION_REGIONS = {
    "opponent": [0.735, 0.12, 0.875, 0.62],
    "player": [0.125, 0.10, 0.265, 0.63],
}
TALL_OPPONENT_PRESENTATION_REGION = [0.705, 0.18, 0.835, 0.60]
CARD_PRESENTATION_REGION = CARD_PRESENTATION_REGIONS["opponent"]
PLAYER_PRESENTATION_CONTEXT_REGION = [0.27, 0.14, 0.40, 0.68]
CHARACTER_SLOT_REGIONS = {
    "opponent": [
        [0.355, 0.13, 0.445, 0.44],
        [0.455, 0.11, 0.545, 0.42],
        [0.555, 0.13, 0.645, 0.44],
    ],
    "player": [
        [0.355, 0.56, 0.445, 0.89],
        [0.455, 0.54, 0.545, 0.87],
        [0.555, 0.56, 0.645, 0.89],
    ],
}
TALL_CHARACTER_SLOT_REGIONS = {
    "opponent": [
        [[0.345, 0.13, 0.435, 0.44], [0.345, 0.17, 0.435, 0.46]],
        [[0.445, 0.15, 0.535, 0.42], [0.445, 0.17, 0.535, 0.46]],
        [[0.545, 0.13, 0.635, 0.44], [0.545, 0.17, 0.635, 0.46]],
    ],
    "player": [
        [[0.345, 0.56, 0.435, 0.89], [0.345, 0.60, 0.435, 0.93]],
        [[0.445, 0.54, 0.535, 0.83], [0.445, 0.58, 0.535, 0.91]],
        [[0.545, 0.56, 0.635, 0.89], [0.545, 0.58, 0.635, 0.87]],
    ],
}
STARTING_HAND_CENTERS = (0.22, 0.36, 0.50, 0.64, 0.78)
STARTING_HAND_REGION = [0.165, 0.29, 0.835, 0.70]
ACTION_HAND_CENTER = 0.57
ACTION_HAND_SPACING = 0.095
ACTION_HAND_REGION = [0.335, 0.69, 0.805, 0.99]
ACTION_HAND_MAX_FAN_WIDTH = 0.48
ELEMENTAL_TUNING_CARD_REGION = [0.858, 0.28, 0.972, 0.73]
ELEMENTAL_TUNING_BANNER_REGION = [0.25, 0.49, 0.82, 0.55]
ELEMENTAL_TUNING_BELOW_REGION = [0.25, 0.57, 0.82, 0.63]


def _crop(frame: np.ndarray, region: list[float]) -> np.ndarray:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = region
    return frame[
        max(0, round(y1 * height)) : min(height, round(y2 * height)),
        max(0, round(x1 * width)) : min(width, round(x2 * width)),
    ]


def _metrics(image: np.ndarray) -> dict[str, float]:
    hsv = np.asarray(Image.fromarray(image).convert("HSV"))
    value = hsv[:, :, 2]
    gray = np.asarray(Image.fromarray(image).convert("L"), dtype=np.int16)
    edge_density = float((np.abs(np.diff(gray, axis=1)) > 25).mean())
    return {
        "brightness_median": round(float(np.median(value)), 6),
        "bright_fraction": round(float((value >= 225).mean()), 6),
        "value_stddev": round(float(np.std(value)), 6),
        "edge_density": round(edge_density, 6),
    }


def _ranked_candidates(
    matcher: CatalogVisualMatcher | None,
    image: np.ndarray,
    entity_kind: str,
    visual_profile: str = "full",
    limit: int = 3,
) -> list[dict[str, Any]]:
    if matcher is None:
        return []
    revision = getattr(getattr(matcher, "catalog", None), "revision", None)
    result = [
        asdict(candidate)
        for candidate in matcher.rank(
            image,
            entity_kind=entity_kind,
            visual_profile=visual_profile,
            limit=limit,
        )
    ]
    if revision is not None:
        for candidate in result:
            candidate["catalog_revision"] = str(revision)
    return result


def _rank_action_candidates(
    matcher: CatalogVisualMatcher | None,
    image: np.ndarray,
    *,
    limit: int = 16,
) -> list[dict[str, Any]]:
    """Rank a fanned card using both its complete and overlay-resistant views."""
    if matcher is None:
        return []
    height, width = image.shape[:2]
    inset = image[
        round(0.08 * height) : round(0.92 * height),
        round(0.05 * width) : round(0.95 * width),
    ]
    view_limit = max(24, limit * 2)
    views = (
        matcher.rank(
            image,
            entity_kind="card",
            visual_profile="upper",
            limit=view_limit,
        ),
        matcher.rank(
            inset,
            entity_kind="card",
            visual_profile="upper",
            limit=view_limit,
        ),
    )
    revision = str(getattr(getattr(matcher, "catalog", None), "revision", ""))
    merged: dict[str, dict[str, Any]] = {}
    for view_index, candidates in enumerate(views):
        for rank, candidate in enumerate(candidates):
            entity_id = str(candidate.entity_id)
            item = merged.setdefault(
                entity_id,
                {
                    "entity_id": entity_id,
                    "entity_kind": str(candidate.entity_kind),
                    "name_en": str(candidate.name_en),
                    "view_scores": [None, None],
                    "view_ranks": [None, None],
                },
            )
            item["view_scores"][view_index] = float(candidate.confidence)
            item["view_ranks"][view_index] = rank + 1

    catalog = getattr(matcher, "catalog", None)
    for entity_id, item in merged.items():
        raw_score, inset_score = item.pop("view_scores")
        scores = [score for score in (raw_score, inset_score) if score is not None]
        card = getattr(catalog, "cards", {}).get(entity_id) if catalog is not None else None
        # Removing the frame makes visually similar food cards less distinct.
        # Preserve the complete-card score for that subtype; other cards benefit
        # from the inset view when cost badges and board overlays are present.
        if card is not None and "food" in getattr(card, "subtypes", ()) and raw_score is not None:
            confidence = float(raw_score)
        else:
            confidence = max(scores, default=0.0)
        item.update(
            {
                "distance": round((1.0 - confidence) * 64),
                "confidence": round(confidence, 6),
                "catalog_revision": revision,
                "view_votes": len(scores),
                "raw_confidence": round(float(raw_score), 6) if raw_score is not None else None,
                "inset_confidence": (
                    round(float(inset_score), 6) if inset_score is not None else None
                ),
            }
        )
    ranked = sorted(
        merged.values(),
        key=lambda item: (
            float(item["confidence"]),
            int(item["view_votes"]),
            -min(rank for rank in item["view_ranks"] if rank is not None),
        ),
        reverse=True,
    )
    return ranked[: max(0, int(limit))]


def _rank_character_candidates(
    matcher: CatalogVisualMatcher | None,
    image: np.ndarray,
    *,
    actor_side: str,
) -> list[dict[str, Any]]:
    """Combine overlay-resistant views of a field character card."""
    if matcher is None:
        return []
    height, width = image.shape[:2]
    weights = (0.3, 0.5, 1.5, 2.0) if actor_side == "opponent" else (0.8, 1.4, 1.4, 0.4)
    variants = [
        (image, "full", weights[0]),
        (
            image[
                round(0.05 * height) : round(0.95 * height),
                round(0.12 * width) : round(0.88 * width),
            ],
            "full",
            weights[1],
        ),
        (
            image[
                round(0.12 * height) : round(0.88 * height),
                round(0.18 * width) : round(0.82 * width),
            ],
            "full",
            weights[2],
        ),
        (
            image[
                round(0.08 * height) : round(0.68 * height),
                round(0.15 * width) : round(0.85 * width),
            ],
            "inner",
            weights[3],
        ),
    ]
    aggregate: dict[str, dict[str, Any]] = {}
    for variant, profile, view_weight in variants:
        for rank, candidate in enumerate(
            matcher.rank(
                variant,
                entity_kind="character",
                visual_profile=profile,
                limit=5,
            )
        ):
            item = aggregate.setdefault(
                candidate.entity_id,
                {
                    "entity_id": candidate.entity_id,
                    "entity_kind": candidate.entity_kind,
                    "name_en": candidate.name_en,
                    "score": 0.0,
                    "appearances": 0,
                    "best_confidence": 0.0,
                },
            )
            item["score"] += (
                max(0.0, candidate.confidence - 0.70) * (1.0 - rank * 0.12) * view_weight
            )
            item["appearances"] += 1
            item["best_confidence"] = max(float(item["best_confidence"]), candidate.confidence)
    ordered = sorted(
        aggregate.values(),
        key=lambda item: (
            float(item["score"]),
            int(item["appearances"]),
            float(item["best_confidence"]),
            str(item["entity_id"]),
        ),
        reverse=True,
    )[:3]
    return [
        {
            "entity_id": item["entity_id"],
            "entity_kind": item["entity_kind"],
            "name_en": item["name_en"],
            "distance": round((1.0 - float(item["best_confidence"])) * 64),
            "confidence": round(float(item["best_confidence"]), 6),
            "view_votes": int(item["appearances"]),
            "consensus_score": round(float(item["score"]), 6),
        }
        for item in ordered
    ]


def _rank_presentation_candidates(
    matcher: CatalogVisualMatcher | None,
    image: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Fuse several artwork views before asserting a presented card's name."""
    if matcher is None:
        return [], None
    height, width = image.shape[:2]
    variants = [
        (image, "full", 1.0),
        (image, "inner", 1.2),
        (
            image[
                round(0.05 * height) : round(0.95 * height),
                round(0.05 * width) : round(0.95 * width),
            ],
            "inner",
            1.0,
        ),
        (
            image[
                round(0.08 * height) : round(0.80 * height),
                round(0.08 * width) : round(0.92 * width),
            ],
            "full",
            0.6,
        ),
    ]
    aggregate: dict[str, dict[str, Any]] = {}
    for variant, profile, view_weight in variants:
        for rank, candidate in enumerate(
            matcher.rank(
                variant,
                entity_kind="card",
                visual_profile=profile,
                limit=8,
            )
        ):
            item = aggregate.setdefault(
                candidate.entity_id,
                {
                    "entity_id": candidate.entity_id,
                    "entity_kind": candidate.entity_kind,
                    "name_en": candidate.name_en,
                    "score": 0.0,
                    "appearances": 0,
                    "best_confidence": 0.0,
                },
            )
            item["score"] += (
                max(0.0, candidate.confidence - 0.75) * max(0.10, 1.0 - rank * 0.12) * view_weight
            )
            item["appearances"] += 1
            item["best_confidence"] = max(float(item["best_confidence"]), candidate.confidence)
    ordered = sorted(
        aggregate.values(),
        key=lambda item: (
            float(item["score"]),
            int(item["appearances"]),
            float(item["best_confidence"]),
        ),
        reverse=True,
    )
    candidates = [
        {
            "entity_id": item["entity_id"],
            "entity_kind": item["entity_kind"],
            "name_en": item["name_en"],
            "distance": round((1.0 - float(item["best_confidence"])) * 64),
            "confidence": round(float(item["best_confidence"]), 6),
            "view_votes": int(item["appearances"]),
            "consensus_score": round(float(item["score"]), 6),
        }
        for item in ordered[:3]
    ]
    if not candidates:
        return candidates, None
    best = candidates[0]
    runner_score = float(candidates[1]["consensus_score"]) if len(candidates) > 1 else 0.0
    if (
        int(best["view_votes"]) < 3
        or float(best["confidence"]) < 0.84
        or float(best["consensus_score"]) - runner_score < 0.02
    ):
        return candidates, None
    return candidates, {
        "entity_id": str(best["entity_id"]),
        "entity_kind": str(best["entity_kind"]),
        "name_en": str(best["name_en"]),
        "distance": int(best["distance"]),
        "confidence": float(best["confidence"]),
        "catalog_revision": matcher.catalog.revision,
        "resolution": "multi_view_presentation_consensus",
    }


def detect_card_presentation(
    frame: np.ndarray,
    matcher: CatalogVisualMatcher | None = None,
    *,
    tall_layout: bool = False,
) -> dict[str, Any] | None:
    """Detect a resolved large-card animation without reading UI text."""
    detections: list[dict[str, Any]] = []
    regions = [(side, region) for side, region in CARD_PRESENTATION_REGIONS.items()]
    if tall_layout:
        regions.append(("opponent", TALL_OPPONENT_PRESENTATION_REGION))
    for actor_side, region in regions:
        card_image = _crop(frame, region)
        metrics = _metrics(card_image)
        flash = metrics["bright_fraction"] >= 0.20 and metrics["value_stddev"] >= 45.0
        artwork = metrics["edge_density"] >= 0.075 and metrics["value_stddev"] >= 40.0
        if tall_layout and region == TALL_OPPONENT_PRESENTATION_REGION and artwork:
            # The alternate crop overlaps ordinary supports on the tall field.
            # A presented card has artwork edges through its full height; this
            # gate avoids four catalog rankings for a textured middle band.
            band_edges = [
                _metrics(band)["edge_density"] for band in np.array_split(card_image, 3, axis=0)
            ]
            artwork = min(band_edges) >= 0.075
        context_metrics: dict[str, float] | None = None
        if actor_side == "player":
            context_metrics = _metrics(_crop(frame, PLAYER_PRESENTATION_CONTEXT_REGION))
            band_edges = [
                _metrics(band)["edge_density"] for band in np.array_split(card_image, 3, axis=0)
            ]
            player_layout = (
                metrics["brightness_median"] >= 140.0
                and context_metrics["brightness_median"] >= 110.0
                and min(band_edges) >= 0.065
            )
            flash = flash and context_metrics["brightness_median"] >= 110.0
            artwork = artwork and player_layout
        if not flash and not artwork:
            continue

        result: dict[str, Any] = {
            "actor_side": actor_side,
            "stage": "artwork" if artwork else "flash",
            "region": region,
            "metrics": metrics,
            "score": round(
                min(
                    1.0,
                    max(
                        metrics["bright_fraction"] / 0.35 if flash else 0.0,
                        metrics["edge_density"] / 0.12 if artwork else 0.0,
                    ),
                ),
                6,
            ),
        }
        if context_metrics is not None:
            result["context_metrics"] = context_metrics
        if artwork:
            result["visual_hash"] = difference_hash(card_image)
            candidates, match = _rank_presentation_candidates(matcher, card_image)
            result["candidates"] = candidates
            if match is not None:
                result["match"] = match
        detections.append(result)
    if not detections:
        return None
    return max(
        detections,
        key=lambda item: (
            int(item.get("match") is not None),
            int(item["stage"] == "artwork"),
            float(item["score"]),
        ),
    )


def detect_elemental_tuning(
    frame: np.ndarray,
    matcher: CatalogVisualMatcher | None = None,
) -> dict[str, Any] | None:
    """Detect the local card revealed at the right during Elemental Tuning."""
    card_image = _crop(frame, ELEMENTAL_TUNING_CARD_REGION)
    metrics = _metrics(card_image)
    banner_metrics = _metrics(_crop(frame, ELEMENTAL_TUNING_BANNER_REGION))
    below_metrics = _metrics(_crop(frame, ELEMENTAL_TUNING_BELOW_REGION))
    banner_contrast = below_metrics["brightness_median"] - banner_metrics["brightness_median"]
    if not (
        metrics["brightness_median"] >= 120.0
        and metrics["bright_fraction"] >= 0.12
        and metrics["value_stddev"] >= 45.0
        and metrics["edge_density"] >= 0.05
        and banner_contrast >= 12.0
    ):
        return None
    result: dict[str, Any] = {
        "actor_side": "player",
        "region": ELEMENTAL_TUNING_CARD_REGION,
        "metrics": metrics,
        "banner_metrics": banner_metrics,
        "banner_contrast": round(banner_contrast, 6),
        "score": round(
            min(
                1.0,
                0.55 + metrics["bright_fraction"] + metrics["edge_density"] * 2.0,
            ),
            6,
        ),
        "visual_hash": difference_hash(card_image),
        "candidates": _ranked_candidates(matcher, card_image, "card", "full"),
    }
    if matcher is not None:
        match = matcher.match(
            card_image,
            entity_kind="card",
            visual_profile="full",
            max_distance=14,
            minimum_margin=1,
        )
        if match is not None:
            result["match"] = asdict(match)
    return result


def observe_character_roster(
    frame: np.ndarray,
    matcher: CatalogVisualMatcher | None = None,
    *,
    tall_layout: bool = False,
) -> list[dict[str, Any]]:
    """Fingerprint visible field-card regions and attach safe catalog candidates."""
    observations: list[dict[str, Any]] = []
    for actor_side, regions in CHARACTER_SLOT_REGIONS.items():
        for slot, region in enumerate(regions):
            candidate_regions = (
                TALL_CHARACTER_SLOT_REGIONS[actor_side][slot] if tall_layout else [region]
            )
            ranked_regions = []
            for candidate_region in candidate_regions:
                candidate_image = _crop(frame, candidate_region)
                candidate_ranking = _rank_character_candidates(
                    matcher,
                    candidate_image,
                    actor_side=actor_side,
                )
                ranked_regions.append(
                    (
                        candidate_ranking[0]["confidence"] if candidate_ranking else 0.0,
                        candidate_region,
                        candidate_image,
                        candidate_ranking,
                    )
                )
            _, region, image, candidates = max(ranked_regions, key=lambda item: item[0])
            visibility_metrics = _metrics(image)
            if actor_side == "opponent" and not (
                visibility_metrics["value_stddev"] >= 25.0
                and visibility_metrics["edge_density"] >= 0.025
            ):
                continue
            observations.append(
                {
                    "actor_side": actor_side,
                    "slot": slot,
                    "layout": "tall" if tall_layout else "reference",
                    "region": region,
                    "visual_hash": difference_hash(image),
                    "candidates": candidates,
                    "visibility_metrics": visibility_metrics,
                }
            )
    return observations


def observe_starting_hand(
    frame: np.ndarray,
    matcher: CatalogVisualMatcher | None = None,
) -> list[dict[str, Any]]:
    """Identify the five visible cards on the Starting Hand screen.

    The screen shows the local player's hand only.  It is therefore logged as
    private evidence and is never inferred for the opponent.
    """
    height, width = frame.shape[:2]
    observations: list[dict[str, Any]] = []
    for slot, center in enumerate(STARTING_HAND_CENTERS):
        x1, x2 = round((center - 0.055) * width), round((center + 0.055) * width)
        y1, y2 = round(0.29 * height), round(0.70 * height)
        image = frame[y1:y2, x1:x2]
        item: dict[str, Any] = {
            "slot": slot,
            "region": [
                round(center - 0.055, 6),
                STARTING_HAND_REGION[1],
                round(center + 0.055, 6),
                STARTING_HAND_REGION[3],
            ],
            "visual_hash": difference_hash(image),
            "candidates": _ranked_candidates(matcher, image, "card"),
        }
        if matcher is not None:
            match = matcher.match(image, entity_kind="card")
            if match is not None:
                item["match"] = asdict(match)
        observations.append(item)
    return observations


def detect_starting_hand_layout(frame: np.ndarray) -> dict[str, Any] | None:
    """Confirm the five upright full-card borders shown after mulligan.

    The post-mulligan reveal omits the localized ``Starting Hand`` title, so it
    cannot rely on the phase template. Transition animations contain the same
    artwork but not ten stable, full-height card borders.
    """
    height, width = frame.shape[:2]
    gray = np.asarray(Image.fromarray(frame).convert("L"), dtype=np.float32)
    band = gray[round(0.30 * height) : round(0.68 * height)]
    if band.size == 0:
        return None
    edge_score = np.abs(np.diff(band, axis=1)).mean(axis=0)
    edges: list[float] = []
    strengths: list[float] = []
    radius = max(1, round(0.012 * width))
    for center in STARTING_HAND_CENTERS:
        for expected in (center - 0.055, center + 0.055):
            position = round(expected * width)
            left = max(0, position - radius)
            right = min(len(edge_score), position + radius + 1)
            if left >= right:
                return None
            local = edge_score[left:right]
            peak = left + int(np.argmax(local))
            edges.append(peak / width)
            strengths.append(float(edge_score[peak]))
    minimum = min(strengths)
    median = float(np.median(strengths))
    if minimum < 20.0 or median < 30.0:
        return None
    confidence = min(0.99, 0.72 + 0.18 * min(1.0, minimum / 35.0) + 0.09 * min(1.0, median / 50.0))
    return {
        "confidence": round(confidence, 6),
        "edge_positions": [round(value, 6) for value in edges],
        "minimum_edge_strength": round(minimum, 6),
        "median_edge_strength": round(median, 6),
    }


def observe_action_hand(
    frame: np.ndarray,
    matcher: CatalogVisualMatcher | None = None,
    hand_count: int = 5,
) -> list[dict[str, Any]]:
    """Observe the local hand's exposed top portions during Action Phase.

    Cards fan and overlap at the bottom of the field. A result is an
    observation, not a draw or discard assertion. The recorder deduplicates
    stable observations and only publishes the local player's private hand.
    """
    height, width = frame.shape[:2]
    observations: list[dict[str, Any]] = []
    visible_count = max(0, min(10, int(hand_count)))
    spacing = min(
        ACTION_HAND_SPACING,
        ACTION_HAND_MAX_FAN_WIDTH / max(1, visible_count - 1),
    )
    centers = [
        ACTION_HAND_CENTER + (slot - (visible_count - 1) / 2) * spacing
        for slot in range(visible_count)
    ]
    for slot, center in enumerate(centers):
        x1, x2 = round((center - 0.045) * width), round((center + 0.045) * width)
        y1, y2 = round(ACTION_HAND_REGION[1] * height), round(ACTION_HAND_REGION[3] * height)
        image = frame[y1:y2, x1:x2]
        item: dict[str, Any] = {
            "slot": slot,
            "region": [
                round(center - 0.045, 6),
                ACTION_HAND_REGION[1],
                round(center + 0.045, 6),
                ACTION_HAND_REGION[3],
            ],
            "visual_hash": difference_hash(image),
            "candidates": _rank_action_candidates(matcher, image),
        }
        observations.append(item)
    return observations


def detect_action_hand_count(frame: np.ndarray) -> dict[str, Any] | None:
    """Count exposed local cards from the regular vertical edges of their fan.

    A hand with N cards produces N+1 strong borders.  The detector deliberately
    ignores weak partial-card geometry during tuning and draw animations; the
    recorder then requires the same result twice before changing state.
    """
    height, width = frame.shape[:2]
    gray = np.asarray(Image.fromarray(frame).convert("L"), dtype=np.float32)
    band = gray[round(0.72 * height) : round(0.98 * height)]
    if band.size == 0:
        return None
    edge_score = np.abs(np.diff(band, axis=1)).mean(axis=0)
    edge_score = np.convolve(edge_score, np.ones(3, dtype=np.float32) / 3.0, mode="same")
    left, right = round(0.25 * width), round(0.90 * width)
    peaks, properties = find_peaks(
        edge_score[left:right],
        distance=max(1, round(0.055 * width)),
        prominence=2.0,
        height=5.0,
    )
    positions = [int(value + left) for value in peaks]
    heights = [float(value) for value in properties.get("peak_heights", [])]
    if len(positions) < 2:
        return None

    best: tuple[int, float, list[int], list[float]] | None = None
    for start in range(len(positions)):
        sequence = [positions[start]]
        sequence_heights = [heights[start]]
        for index in range(start + 1, len(positions)):
            gap = (positions[index] - sequence[-1]) / width
            if 0.055 <= gap <= 0.12:
                sequence.append(positions[index])
                sequence_heights.append(heights[index])
            elif gap > 0.12:
                break
        card_count = len(sequence) - 1
        median_height = float(np.median(sequence_heights))
        candidate = (card_count, median_height, sequence, sequence_heights)
        if best is None or (card_count, median_height) > (best[0], best[1]):
            best = candidate

    # Allow slightly lower edge strengths on real-world video where bloom or compression
    # reduces peak heights. Lowered the median height threshold from 22.0 -> 12.0
    # to be more tolerant while still requiring meaningful peaks.
    if best is None or best[0] < 1 or best[0] > 10 or best[1] < 12.0:
        return None
    card_count, median_height, sequence, _ = best
    lower_band = gray[round(0.90 * height) : round(0.98 * height)]
    lower_score = np.abs(np.diff(lower_band, axis=1)).mean(axis=0)
    lower_score = np.convolve(
        lower_score,
        np.ones(3, dtype=np.float32) / 3.0,
        mode="same",
    )
    lower_values = [float(lower_score[position]) for position in sequence]
    lower_coverage = sum(value >= 12.0 for value in lower_values) / len(lower_values)
    # Allow lower coverage tolerance for the bottom band where overlays or
    # compression may hide lower-edge strengths. If the median peak height is
    # strong (>30), accept even when the bottom band is partially occluded; in
    # weaker median cases require modest bottom coverage.
    # If the bottom-band has very little edge energy across all positions then
    # the detected vertical edges likely stop above the bottom of the card; do
    # not accept in that case even if median peak heights are high.
    if best is not None and best[1] >= 30.0 and not any(value >= 6.0 for value in lower_values):
        return None
    if lower_coverage < 0.25 and best[1] < 30.0:
        return None
    regularity = 1.0
    gaps = np.diff(sequence) / width
    if len(gaps) > 1:
        regularity = max(0.0, 1.0 - float(np.std(gaps)) / 0.025)
    # Boosted confidence formula to allow edge cases with weak but valid edges
    # to produce usable count detections. Base starts at 0.80 (up from 0.68) to
    # ensure action hand counts are more readily available for identity matching.
    confidence = min(0.98, 0.80 + 0.15 * regularity + 0.03 * min(1.0, median_height / 40.0))
    return {
        "count": card_count,
        "confidence": round(confidence, 6),
        "edge_positions": [round(value / width, 6) for value in sequence],
        "median_edge_strength": round(median_height, 6),
        "lower_edge_coverage": round(lower_coverage, 6),
    }
