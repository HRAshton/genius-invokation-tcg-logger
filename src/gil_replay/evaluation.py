from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .canonical import strict_json_loads
from .ledger import verify_bundle


class EvaluationError(ValueError):
    """The annotation dataset is unsafe or does not match its declared schema."""


def _safe_relative(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise EvaluationError(f"Path must stay below its root: {relative}")
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise EvaluationError(f"Path escapes its root: {relative}")
    return resolved


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _detector(kind: str) -> str:
    if kind.startswith("battle_"):
        return "battle"
    if kind == "character_identified":
        return "roster"
    if kind == "hand_snapshot":
        return "hand"
    if kind == "card_played":
        return "played_card"
    if kind in {"cards_drawn", "card_tuned", "card_discarded"}:
        return "hand_lifecycle"
    return kind


def _payload_contains(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and _payload_contains(actual[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(
                _payload_contains(left, right) for left, right in zip(actual, expected, strict=True)
            )
        )
    return actual == expected


def _identity(event: dict[str, Any]) -> str | list[str | None] | None:
    payload = event.get("payload", {})
    kind = str(event.get("kind", ""))
    if kind in {"character_identified", "card_played", "card_tuned", "card_discarded"}:
        value = payload.get("name_en")
        return str(value) if value else None
    if kind == "hand_snapshot":
        return [
            str((card.get("match") or {}).get("name_en"))
            if isinstance(card, dict) and (card.get("match") or {}).get("name_en")
            else None
            for card in payload.get("cards", [])
        ]
    return None


def _identity_score(expected: Any, actual: Any) -> tuple[int, int, bool]:
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            total = sum(value is not None for value in expected)
            return 0, total, False
        scored = [
            (left, right) for left, right in zip(expected, actual, strict=True) if left is not None
        ]
        correct = sum(left == right for left, right in scored)
        return correct, len(scored), correct == len(scored)
    if expected is None:
        return 0, 0, True
    return int(expected == actual), 1, expected == actual


def _blank_metrics() -> dict[str, int]:
    return {
        "true_positives": 0,
        "false_positives": 0,
        "false_negatives": 0,
        "identity_correct": 0,
        "identity_expected": 0,
        "identity_unresolved": 0,
        "identity_predictions": 0,
    }


def _add_metrics(target: dict[str, int], source: dict[str, int]) -> None:
    for key in target:
        target[key] += source[key]


def _finish_metrics(raw: dict[str, int]) -> dict[str, Any]:
    tp, fp, fn = raw["true_positives"], raw["false_positives"], raw["false_negatives"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    identity_expected = raw["identity_expected"]
    identity_predictions = raw["identity_predictions"]
    return {
        **raw,
        "precision": round(precision, 6) if precision is not None else None,
        "recall": round(recall, 6) if recall is not None else None,
        "exact_name_accuracy": (
            round(raw["identity_correct"] / identity_expected, 6) if identity_expected else None
        ),
        "unresolved_rate": (
            round(raw["identity_unresolved"] / identity_predictions, 6)
            if identity_predictions
            else None
        ),
    }


def _prediction_identity_counts(event: dict[str, Any]) -> tuple[int, int]:
    identity = _identity(event)
    if isinstance(identity, list):
        return sum(value is None for value in identity), len(identity)
    if event.get("kind") in {
        "character_identified",
        "card_played",
        "card_tuned",
        "card_discarded",
    }:
        return int(identity is None), 1
    return 0, 0


def _match_events(expected, predictions):
    """Maximize exact matches, then compatible pairs, then minimize timing error."""
    assignments = {}
    for kind in sorted({item["kind"] for item in expected}):
        rows = [i for i, item in enumerate(expected) if item["kind"] == kind]
        columns = [i for i, event in enumerate(predictions) if event.get("kind") == kind]
        if not columns:
            continue
        size = len(rows)
        match_bonus = size + 1
        exact_bonus = match_bonus ** 2
        unmatched = exact_bonus + match_bonus
        # Each annotation has a dummy unmatched column. The penalties dominate
        # the sum of all normalized timing errors, so identity takes precedence.
        costs = np.full((size, len(columns) + size), unmatched + 1.0)
        costs[:, len(columns):] = unmatched
        scale = max(1, *(int(expected[i].get("tolerance_ms", 750)) for i in rows))
        for row, i in enumerate(rows):
            annotation = expected[i]
            at_ms = int(annotation.get("at_ms", 0))
            tolerance = int(annotation.get("tolerance_ms", 750))
            for column, j in enumerate(columns):
                event = predictions[j]
                distance = abs(int(event.get("at_ms", 0)) - at_ms)
                if distance > tolerance or (
                    "actor" in annotation and event.get("actor") != annotation["actor"]
                ) or not _payload_contains(event.get("payload", {}), annotation.get("payload", {})):
                    continue
                _, _, exact = _identity_score(annotation.get("identity"), _identity(event))
                costs[row, column] = distance / scale + (0 if exact else exact_bonus)
        matched_rows, matched_columns = linear_sum_assignment(costs)
        for row, column in zip(matched_rows, matched_columns, strict=True):
            if column < len(columns) and costs[row, column] < unmatched:
                assignments[rows[row]] = columns[column]
    return assignments


def _observation_metrics(expected: Any, predictions: Any, scored: Any, unknown_paths: Any) -> dict[str, Any]:
    """Score explicitly annotated observations independently of Replay events.

    Unknown paths are relative to the observation value. Missing and null
    fields count as unknown only when the dataset explicitly requests them.
    """
    if not isinstance(expected, list) or not isinstance(predictions, list):
        raise EvaluationError("Observation annotations and predictions must be lists")
    if not isinstance(scored, list) or any(not isinstance(k, str) or not k for k in scored):
        raise EvaluationError("scored_observation_kinds must contain nonempty strings")
    if not isinstance(unknown_paths, dict) or any(
        not isinstance(k, str) or not isinstance(paths, list)
        or any(not isinstance(p, str) or not p or any(not part for part in p.split('.')) for p in paths)
        for k, paths in unknown_paths.items()
    ):
        raise EvaluationError("Invalid unknown_observation_paths")
    annotations = []
    for item in expected:
        if (not isinstance(item, dict) or not isinstance(item.get("kind"), str)
                or not item["kind"] or type(item.get("at_ms")) is not int or item["at_ms"] < 0
                or type(item.get("tolerance_ms", 750)) is not int
                or item.get("tolerance_ms", 750) < 0 or "value" not in item):
            raise EvaluationError("Invalid observation annotation")
        annotations.append({"kind": item["kind"], "at_ms": item["at_ms"],
                            "tolerance_ms": item.get("tolerance_ms", 750),
                            "payload": {"value": item["value"], **(
                                {"detector": item["detector"]} if "detector" in item else {})}})
    kinds = set(scored) | {item["kind"] for item in annotations}
    selected = [item for item in predictions if item.get("kind") in kinds]
    normalized = [{"kind": item["kind"], "at_ms": item["at_ms"],
                   "payload": {"value": item["value"], "detector": item["detector"]}}
                  for item in selected]
    matches = _match_events(annotations, normalized)
    result: dict[str, Any] = {}
    for kind in sorted(kinds):
        expected_count = sum(item["kind"] == kind for item in annotations)
        actual = [item for item in selected if item["kind"] == kind]
        tp = sum(annotations[i]["kind"] == kind for i in matches)
        unknown = total = 0
        for item in actual:
            for path in unknown_paths.get(kind, []):
                value = item["value"]
                for part in path.split('.'):
                    value = value.get(part) if isinstance(value, dict) else None
                total += 1
                unknown += value is None
        result[kind] = {"true_positives": tp, "false_positives": len(actual) - tp,
                        "false_negatives": expected_count - tp,
                        "precision": round(tp / len(actual), 6) if actual else None,
                        "recall": round(tp / expected_count, 6) if expected_count else None,
                        "unknown_fields": unknown, "scored_fields": total,
                        "unknown_rate": round(unknown / total, 6) if total else None}
    return result


def evaluate_dataset(
    annotations: dict[str, Any],
    bundle_root: Path,
    *,
    source_root: Path | None = None,
) -> dict[str, Any]:
    if annotations.get("schema_version") != 1:
        raise EvaluationError("Unsupported annotation schema_version; expected 1")
    fixtures = annotations.get("fixtures")
    if not isinstance(fixtures, list) or not fixtures:
        raise EvaluationError("annotations.fixtures must be a non-empty list")

    bundle_root = bundle_root.resolve()
    source_root = source_root.resolve() if source_root is not None else None
    integrity_errors: list[str] = []
    semantic_errors: list[str] = []
    state_errors: list[str] = []
    warnings: list[str] = []
    overall = _blank_metrics()
    by_detector: dict[str, dict[str, int]] = defaultdict(_blank_metrics)
    by_video: dict[str, dict[str, int]] = {}
    observation_by_video: dict[str, dict[str, Any]] = {}
    observation_totals: dict[str, dict[str, int]] = {}
    seen_fixture_ids: set[str] = set()

    for fixture in fixtures:
        if not isinstance(fixture, dict) or not fixture.get("id"):
            raise EvaluationError("Every fixture requires a stable id")
        fixture_id = str(fixture["id"])
        if fixture_id in seen_fixture_ids:
            raise EvaluationError(f"Duplicate fixture id: {fixture_id}")
        seen_fixture_ids.add(fixture_id)
        source = fixture.get("source", {})
        expected_sha = str(source.get("sha256", "")).lower()
        if len(expected_sha) != 64 or any(
            value not in "0123456789abcdef" for value in expected_sha
        ):
            raise EvaluationError(f"{fixture_id}: source.sha256 must be a SHA-256 hex digest")
        if source_root is None:
            warnings.append(f"{fixture_id}: source hash was pinned but not checked")
        else:
            source_path = _safe_relative(source_root, str(source.get("file", "")))
            if not source_path.is_file():
                integrity_errors.append(f"{fixture_id}: source file is missing")
            elif _sha256(source_path) != expected_sha:
                integrity_errors.append(f"{fixture_id}: source SHA-256 mismatch")

        pattern = str(fixture.get("bundle", ""))
        _safe_relative(bundle_root, pattern)
        bundles = sorted(path for path in bundle_root.glob(pattern) if path.is_file())
        if len(bundles) != 1:
            integrity_errors.append(
                f"{fixture_id}: expected one bundle for {pattern!r}, found {len(bundles)}"
            )
            by_video[fixture_id] = _blank_metrics()
            continue
        # The glob itself is checked above, but each concrete match may be a
        # symlink pointing outside the dataset.
        bundle_path = _safe_relative(bundle_root, str(bundles[0].relative_to(bundle_root)))
        try:
            bundle = strict_json_loads(bundle_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError) as error:
            integrity_errors.append(f"{fixture_id}: cannot read bundle: {error}")
            by_video[fixture_id] = _blank_metrics()
            continue
        verification = verify_bundle(bundle)
        if not verification["valid"]:
            integrity_errors.extend(
                f"{fixture_id}: bundle integrity: {error}" for error in verification["errors"]
            )
            by_video[fixture_id] = _blank_metrics()
            continue

        expected = fixture.get("expected", {})
        if "observations" in expected or "scored_observation_kinds" in expected:
            observation_metrics = _observation_metrics(
                expected.get("observations", []), bundle.get("observations", []),
                expected.get("scored_observation_kinds", []),
                expected.get("unknown_observation_paths", {}),
            )
            observation_by_video[fixture_id] = observation_metrics
            for kind, values in observation_metrics.items():
                totals = observation_totals.setdefault(kind, dict.fromkeys(
                    ("true_positives", "false_positives", "false_negatives", "unknown_fields", "scored_fields"), 0
                ))
                for key in totals:
                    totals[key] += values[key]
                if values["false_positives"] or values["false_negatives"]:
                    semantic_errors.append(f"{fixture_id}: observation mismatch for {kind}")
        final_state = bundle.get("final_state", {})
        # V4 leaves the round unknown before the first recorded transition.
        # Annotation round_count is recording-relative, not the absolute game round.
        actual_round = final_state.get("round")
        if actual_round is None:
            actual_round = 0
        if int(expected.get("round_count", -1)) != actual_round:
            state_errors.append(f"{fixture_id}: round count mismatch")
        expected_battle = expected.get("final_battle")
        if expected_battle and not _payload_contains(
            final_state.get("battle", {}), expected_battle
        ):
            state_errors.append(f"{fixture_id}: final battle mismatch")

        expected_events = expected.get("events", [])
        if not isinstance(expected_events, list):
            raise EvaluationError(f"{fixture_id}: expected.events must be a list")
        for annotation in expected_events:
            if not isinstance(annotation, dict) or not isinstance(annotation.get("kind"), str) or not annotation["kind"]:
                raise EvaluationError(f"{fixture_id}: expected event requires a kind")
            if int(annotation.get("tolerance_ms", 750)) < 0:
                raise EvaluationError(f"{fixture_id}: tolerance_ms cannot be negative")
        explicit_kinds = expected.get("scored_kinds", [])
        if not isinstance(explicit_kinds, list) or any(
            not isinstance(kind, str) or not kind for kind in explicit_kinds
        ):
            raise EvaluationError(f"{fixture_id}: expected.scored_kinds must be a list of event kinds")
        scored_kinds = {item["kind"] for item in expected_events} | set(explicit_kinds)
        predictions = [
            event for event in bundle.get("events", []) if str(event.get("kind")) in scored_kinds
        ]
        assignments = _match_events(expected_events, predictions)
        unused = set(range(len(predictions))) - set(assignments.values())
        fixture_metrics = _blank_metrics()

        for annotation_index, annotation in enumerate(expected_events):
            kind = annotation["kind"]
            at_ms = int(annotation.get("at_ms", 0))
            detector = _detector(kind)
            event_metrics = _blank_metrics()
            if annotation_index not in assignments:
                event_metrics["false_negatives"] = 1
                _, total, _ = _identity_score(annotation.get("identity"), None)
                event_metrics["identity_expected"] = total
                semantic_errors.append(f"{fixture_id}: missing {kind} near {at_ms} ms")
            else:
                index = assignments[annotation_index]
                predicted = predictions[index]
                expected_identity = annotation.get("identity")
                correct, total, exact = _identity_score(expected_identity, _identity(predicted))
                event_metrics["identity_correct"] = correct
                event_metrics["identity_expected"] = total
                unresolved, identity_predictions = _prediction_identity_counts(predicted)
                event_metrics["identity_unresolved"] = unresolved
                event_metrics["identity_predictions"] = identity_predictions
                if exact:
                    event_metrics["true_positives"] = 1
                else:
                    event_metrics["false_positives"] = 1
                    event_metrics["false_negatives"] = 1
                    semantic_errors.append(
                        f"{fixture_id}: identity mismatch for {kind} at {at_ms} ms"
                    )
            _add_metrics(fixture_metrics, event_metrics)
            _add_metrics(by_detector[detector], event_metrics)

        for index in sorted(unused):
            predicted = predictions[index]
            extra = _blank_metrics()
            extra["false_positives"] = 1
            unresolved, identity_predictions = _prediction_identity_counts(predicted)
            extra["identity_unresolved"] = unresolved
            extra["identity_predictions"] = identity_predictions
            _add_metrics(fixture_metrics, extra)
            _add_metrics(by_detector[_detector(str(predicted["kind"]))], extra)
            semantic_errors.append(
                f"{fixture_id}: unexpected {predicted['kind']} at {predicted['at_ms']} ms"
            )

        by_video[fixture_id] = fixture_metrics
        _add_metrics(overall, fixture_metrics)

    observation_summary = {}
    for kind, values in sorted(observation_totals.items()):
        tp, fp, fn = (values[key] for key in ("true_positives", "false_positives", "false_negatives"))
        fields = values["scored_fields"]
        observation_summary[kind] = {
            **values, "precision": round(tp / (tp + fp), 6) if tp + fp else None,
            "recall": round(tp / (tp + fn), 6) if tp + fn else None,
            "unknown_rate": round(values["unknown_fields"] / fields, 6) if fields else None,
        }
    semantic_errors = state_errors + semantic_errors
    return {
        "valid": not integrity_errors and not semantic_errors,
        "integrity_valid": not integrity_errors,
        "semantic_valid": not semantic_errors,
        "dataset_id": str(annotations.get("dataset_id", "")),
        "integrity_errors": integrity_errors,
        "semantic_errors": semantic_errors,
        "state_errors": state_errors,
        "warnings": warnings,
        "observation_metrics": {"per_kind": observation_summary, "per_video": observation_by_video},
        "metrics": {
            "overall": _finish_metrics(overall),
            "per_detector": {
                key: _finish_metrics(value) for key, value in sorted(by_detector.items())
            },
            "per_video": {key: _finish_metrics(value) for key, value in sorted(by_video.items())},
        },
    }


def load_annotations(path: Path) -> dict[str, Any]:
    value = strict_json_loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise EvaluationError("Annotation root must be an object")
    return value
