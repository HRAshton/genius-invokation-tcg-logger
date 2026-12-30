"""Reproducible single-match recording benchmarks with explicit acceptance gates."""
from __future__ import annotations

import json
import math
import platform
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

from . import __version__
from .atomic_files import atomic_write_bytes
from .auto import build_auto_bundle
from .calibration import CalibrationProfiles
from .catalog import CardCatalog
from .evaluation import (
    EvaluationError,
    _observation_metrics,
    _safe_relative,
    _sha256,
    evaluate_dataset,
    load_annotations,
)
from .ledger import verify_bundle


def _write(path: Path, value: dict[str, Any]) -> None:
    atomic_write_bytes(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def _validate_policy(policy: dict[str, Any]) -> None:
    if not isinstance(policy, dict) or policy.get("schema_version") != 1:
        raise EvaluationError("Acceptance policy requires schema_version 1")
    targets = policy.get("targets")
    observation_targets = policy.get("observation_targets", {})
    if not isinstance(targets, dict) or not isinstance(observation_targets, dict) or not (
        targets or observation_targets
    ):
        raise EvaluationError("Acceptance policy requires targets or observation_targets")
    allowed = {
        "min_precision", "min_recall", "min_exact_name_accuracy", "max_unresolved_rate",
        "min_expected_events", "min_identity_expected",
    }
    for scope, limits in targets.items():
        if not isinstance(scope, str) or not scope or not isinstance(limits, dict) or not limits:
            raise EvaluationError("Each acceptance target requires nonempty metric limits")
        for name, limit in limits.items():
            if name not in allowed or isinstance(limit, bool) or not isinstance(limit, int | float):
                raise EvaluationError(f"Invalid acceptance limit: {scope}.{name}")
            if not math.isfinite(limit) or limit < 0:
                raise EvaluationError(f"Invalid acceptance limit: {scope}.{name}")
            if name in {"min_expected_events", "min_identity_expected"}:
                if not isinstance(limit, int) or limit < 1:
                    raise EvaluationError(f"Sample minima must be positive integers: {scope}.{name}")
            elif limit > 1:
                raise EvaluationError(f"Rate limits must be between zero and one: {scope}.{name}")
    for kind, limits in observation_targets.items():
        if not isinstance(kind, str) or not kind or not isinstance(limits, dict) or not limits:
            raise EvaluationError("Invalid observation target")
        for name, limit in limits.items():
            if (name not in ("min_precision", "min_recall", "max_unknown_rate", "min_expected")
                    or isinstance(limit, bool) or not isinstance(limit, int | float)
                    or not math.isfinite(limit) or limit < 0
                    or (name == "min_expected" and (type(limit) is not int or limit < 1))
                    or (name != "min_expected" and limit > 1)):
                raise EvaluationError(f"Invalid observation limit: {kind}.{name}")


def acceptance_result(evaluation: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    """Undefined metrics and absent detectors fail rather than silently passing."""
    _validate_policy(policy)
    failures = list(evaluation["integrity_errors"]) + list(evaluation["state_errors"])
    metrics = evaluation["metrics"]
    for scope, limits in policy["targets"].items():
        values = metrics["overall"] if scope == "overall" else metrics["per_detector"].get(scope)
        if values is None:
            failures.append(f"{scope}: no scored samples")
            continue
        available = {
            **values,
            "expected_events": values["true_positives"] + values["false_negatives"],
        }
        for name, limit in limits.items():
            direction, metric = name.split("_", 1)
            actual = available.get(metric)
            if actual is None or (direction == "min" and actual < limit) or (
                direction == "max" and actual > limit
            ):
                failures.append(f"{scope}.{name}: observed {actual!r}, required {limit}")
    for kind, limits in policy.get("observation_targets", {}).items():
        values = evaluation.get("observation_metrics", {}).get("per_kind", {}).get(kind)
        for name, limit in limits.items():
            metric = name.split("_", 1)[1]
            actual = (values["true_positives"] + values["false_negatives"]
                      if values and metric == "expected" else values.get(metric) if values else None)
            if actual is None or (name.startswith("min_") and actual < limit) or (
                name.startswith("max_") and actual > limit
            ):
                failures.append(f"observation.{kind}.{name}: observed {actual!r}, required {limit}")
    return {"passed": not failures, "failures": failures, "policy": policy}


def run_benchmark(
    annotations_path: Path,
    source_root: Path,
    catalog_path: Path,
    output: Path,
    *,
    fps: float = 4.0,
    policy_path: Path | None = None,
    profiles: CalibrationProfiles | None = None,
) -> dict[str, Any]:
    if not math.isfinite(fps) or fps <= 0:
        raise EvaluationError("Benchmark fps must be finite and positive")
    annotations = load_annotations(annotations_path)
    annotations_hash = _sha256(annotations_path)
    policy = None
    policy_hash = None
    if policy_path is not None:
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        _validate_policy(policy)
        policy_hash = _sha256(policy_path)
    fixtures = annotations.get("fixtures")
    if annotations.get("schema_version") != 1 or not isinstance(fixtures, list) or not fixtures:
        raise EvaluationError("Benchmark requires a version 1 dataset with fixtures")
    catalog = CardCatalog.load(catalog_path.resolve())
    catalog_hash = _sha256(catalog_path)
    index_path = catalog.visual_index_path
    index_hash = _sha256(index_path) if index_path is not None else None
    sources = []
    seen = set()
    normalized = deepcopy(annotations)
    for index, fixture in enumerate(normalized["fixtures"], 1):
        if not isinstance(fixture, dict):
            raise EvaluationError("Fixture must be an object")
        fixture_id = fixture.get("id")
        if not isinstance(fixture_id, str) or not fixture_id or fixture_id in seen:
            raise EvaluationError("Fixture IDs must be unique nonempty strings")
        seen.add(fixture_id)
        source = fixture.get("source")
        expected = fixture.get("expected")
        if not isinstance(source, dict) or not isinstance(source.get("file"), str) or not source["file"]:
            raise EvaluationError(f"{fixture_id}: missing source file")
        if not isinstance(expected, dict) or not isinstance(expected.get("round_count"), int):
            raise EvaluationError(f"{fixture_id}: missing annotated round count")
        events = expected.get("events", [])
        kinds = expected.get("scored_kinds", [])
        observations = expected.get("observations", [])
        observation_kinds = expected.get("scored_observation_kinds", [])
        if (not isinstance(events, list) or not isinstance(kinds, list)
                or not isinstance(observations, list) or not isinstance(observation_kinds, list)
                or not (events or kinds or observations or observation_kinds)):
            raise EvaluationError(f"{fixture_id}: declare scored events or explicit negative kinds")
        _observation_metrics(observations, [], observation_kinds,
                             expected.get("unknown_observation_paths", {}))
        for event in events:
            if not isinstance(event, dict) or not isinstance(event.get("kind"), str) or not event["kind"]:
                raise EvaluationError(f"{fixture_id}: invalid event annotation")
            if type(event.get("at_ms")) is not int or event["at_ms"] < 0:
                raise EvaluationError(f"{fixture_id}: annotated at_ms must be nonnegative integer")
            if type(event.get("tolerance_ms", 750)) is not int or event.get("tolerance_ms", 750) < 0:
                raise EvaluationError(f"{fixture_id}: invalid timing tolerance")
        if any(not isinstance(kind, str) or not kind for kind in kinds):
            raise EvaluationError(f"{fixture_id}: invalid scored kind")
        video = _safe_relative(source_root, source["file"])
        digest = _sha256(video)
        if digest != str(source.get("sha256", "")).lower():
            raise EvaluationError(f"{fixture_id}: source SHA-256 mismatch")
        # Evaluation paths refer only to generated output, never user-provided
        # paths or glob patterns. Preserve the original dataset hash separately.
        fixture["bundle"] = f"fixture-{index:04d}.gil.json"
        sources.append((fixture, video, digest))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    bundles = output / "bundles"
    bundles.mkdir()
    errors = []
    for index, (fixture, video, digest) in enumerate(sources, 1):
        try:
            bundle = build_auto_bundle(
                video, observer_id=fixture.get("observer_id", "player"),
                opponent_id=fixture.get("opponent_id", "opponent"),
                match_id=f"benchmark-{index:04d}", fps=fps, catalog=catalog,
                profiles=profiles,
            )
            verification = verify_bundle(bundle)
            if not verification["valid"]:
                raise EvaluationError("Generated bundle failed verification")
            if _sha256(video) != digest:
                raise EvaluationError("Source changed during recognition")
            _write(bundles / fixture["bundle"], bundle)
        except (OSError, ValueError, RuntimeError) as error:
            errors.append(f"{fixture['id']}: {type(error).__name__}: {error}")
    evaluation = evaluate_dataset(normalized, bundles, source_root=source_root)
    if _sha256(catalog_path) != catalog_hash or (
        index_path is not None and _sha256(index_path) != index_hash
    ):
        errors.append("Catalog inputs changed during recognition")
    if errors:
        evaluation["integrity_errors"].extend(errors)
        evaluation["integrity_valid"] = evaluation["valid"] = False
    gate = acceptance_result(evaluation, policy) if policy is not None else None
    report = {
        "format": "gil-recognition-benchmark",
        "version": 1,
        "inputs": {
            "annotations_sha256": annotations_hash,
            "policy_sha256": policy_hash,
            "calibration_sha256": profiles.fingerprint() if profiles else None,
            "catalog_sha256": catalog_hash,
            "visual_index_sha256": index_hash,
            "catalog": catalog.summary(),
            "fps": fps,
            "replay_schema_version": 4,
            "gil_version": __version__,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "fixtures": [
                {"id": fixture["id"], "source_sha256": digest, "bundle": fixture["bundle"]}
                for fixture, _, digest in sources
            ],
        },
        "evaluation": evaluation,
        "acceptance": gate,
        "passed": gate["passed"] if gate is not None else evaluation["valid"],
    }
    _write(output / "annotations.json", normalized)
    _write(output / "report.json", report)
    return report
