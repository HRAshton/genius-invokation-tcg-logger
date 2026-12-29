"""Repeated offline runtime measurements in independent logger processes."""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

from . import __version__
from .atomic_files import atomic_write_bytes
from .catalog import CardCatalog
from .evaluation import _sha256
from .ledger import verify_bundle
from .proof import verify_proof_package
from .stream import run_stream_logger

_LIMITS = {
    "min_processing_realtime_factor": "min",
    "min_effective_processing_fps": "min",
    "min_media_seconds": "min",
    "max_peak_rss_bytes": "max",
    "max_output_bytes": "max",
    "max_elapsed_seconds": "max",
    "max_cpu_seconds": "max",
}


def _write(path: Path, value: dict[str, Any]) -> None:
    atomic_write_bytes(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def _policy(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"schema_version": 1, "limits": {}}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("Runtime policy requires schema_version 1")
    limits = value.get("limits")
    if not isinstance(limits, dict) or not limits:
        raise ValueError("Runtime policy requires nonempty limits")
    for key, limit in limits.items():
        if (key not in _LIMITS or isinstance(limit, bool) or not isinstance(limit, (int, float))
                or not math.isfinite(limit) or limit <= 0):
            raise ValueError(f"Invalid runtime limit: {key}")
    return value


def _worker(source: Path, catalog_path: Path, output: Path, fps: float, proof: bool,
            schema_version: int) -> None:
    # CPU time and peak RSS are for this fresh Python logger process, excluding
    # the FFmpeg child. Wall time includes decoding, recognition and output.
    cpu_started = time.process_time()
    catalog = CardCatalog.load(catalog_path)
    summary = run_stream_logger(str(source), output, fps=fps, catalog=catalog,
                                proof_reports=proof, realtime=False, schema_version=schema_version)
    summary["cpu_seconds"] = time.process_time() - cpu_started
    _write(output / "worker-result.json", summary)


def _run_worker(source: Path, catalog: Path, output: Path, fps: float, proof: bool,
                schema_version: int) -> dict[str, Any]:
    command = [sys.executable, "-m", "gil_replay.runtime_benchmark",
               str(source), str(catalog), str(output), str(fps),
               "--replay-version", str(schema_version)]
    if proof:
        command.append("--proof")
    environment = dict(os.environ, GIL_CATALOG_OFFLINE="1", GIL_CATALOG_NPM_CHECK="0")
    # Keep diagnostic output private with the benchmark artifacts. In
    # particular FFmpeg can print a local path on failure.
    with (output / "worker.log").open("wb") as log:
        subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads((output / "worker-result.json").read_text(encoding="utf-8"))


def _measure(summary: dict[str, Any], root: Path, expected_matches: int, proof: bool) -> tuple[dict, list[str]]:
    errors = []
    metrics = {key: summary.get(key) for key in (
        "analyzed_frame_count", "media_seconds", "elapsed_seconds", "effective_processing_fps",
        "processing_realtime_factor", "peak_rss_bytes", "cpu_seconds",
    )}
    metrics["output_bytes"] = sum(
        path.stat().st_size for path in root.rglob("*")
        if path.is_file() and path.name not in {"worker.log", "worker-result.json"}
    )
    if summary.get("termination") != "eof":
        errors.append("Logger did not reach normal end of input")
    if not isinstance(metrics["analyzed_frame_count"], int) or metrics["analyzed_frame_count"] <= 0:
        errors.append("No analyzed frames")
    for key in ("media_seconds", "elapsed_seconds", "effective_processing_fps",
                "processing_realtime_factor", "cpu_seconds"):
        value = metrics[key]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            errors.append(f"Invalid runtime measurement: {key}")
    matches = summary.get("matches", [])
    reports = summary.get("proof_reports", [])
    metrics["matches"] = len(matches)
    metrics["proof_reports"] = len(reports)
    if len(matches) != expected_matches:
        errors.append(f"Expected {expected_matches} matches, got {len(matches)}")
    if summary.get("proof_failures"):
        errors.append("Proof generation failed")
    if len(reports) != (expected_matches if proof else 0):
        errors.append("Unexpected proof report count")

    def checked_path(name: str) -> Path:
        path = Path(name).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Worker output escapes run directory")
        return path

    for name in matches:
        result = verify_bundle(json.loads(checked_path(name).read_text(encoding="utf-8")))
        if not result["valid"]:
            errors.append("Generated match failed verification")
    for name in reports:
        if not verify_proof_package(checked_path(name).parent)["valid"]:
            errors.append("Generated proof failed verification")
    return metrics, errors


def run_runtime_benchmark(
    source: Path, catalog_path: Path, output: Path, *, expected_sha256: str,
    expected_matches: int, fps: float = 4.0, repeats: int = 3,
    proof: bool = False, policy_path: Path | None = None,
    schema_version: int = 3,
) -> dict[str, Any]:
    if schema_version not in {3, 4}:
        raise ValueError("Benchmark replay version must be 3 or 4")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Analysis fps must be finite and positive")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Repeats must be a positive integer")
    if type(expected_matches) is not int or expected_matches < 0:
        raise ValueError("Expected matches must be a nonnegative integer")
    source, catalog_path, output = source.resolve(), catalog_path.resolve(), output.resolve()
    if not source.is_file():
        raise ValueError("Runtime benchmark requires a local recording")
    source_hash = _sha256(source)
    if source_hash != expected_sha256.lower():
        raise ValueError("Recording SHA-256 mismatch")
    policy = _policy(policy_path)
    catalog = CardCatalog.load(catalog_path)
    catalog_hash = _sha256(catalog_path)
    visual_index = catalog.visual_index_path
    index_hash = _sha256(visual_index) if visual_index is not None else None
    output.mkdir(parents=True, exist_ok=False)
    runs: list[dict[str, Any]] = []
    failures: list[str] = []
    for number in range(1, repeats + 1):
        directory = output / f"run-{number:03d}"
        directory.mkdir()
        metrics: dict[str, Any] = {}
        errors: list[str] = []
        try:
            summary = _run_worker(source, catalog_path, directory, fps, proof, schema_version)
            metrics, errors = _measure(summary, directory, expected_matches, proof)
            for key, limit in policy["limits"].items():
                actual = metrics.get(key.split("_", 1)[1])
                if (not isinstance(actual, (int, float)) or not math.isfinite(actual)
                        or (_LIMITS[key] == "min" and actual < limit)
                        or (_LIMITS[key] == "max" and actual > limit)):
                    errors.append(f"{key}: observed {actual!r}, required {limit}")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, KeyError, TypeError) as error:
            errors.append(f"{type(error).__name__}: {error}")
        runs.append({"run": number, "directory": directory.name, "metrics": metrics,
                     "passed": not errors, "errors": errors})
        failures.extend(f"run {number}: {error}" for error in errors)
    if _sha256(source) != source_hash or _sha256(catalog_path) != catalog_hash or (
        visual_index is not None and _sha256(visual_index) != index_hash
    ):
        failures.append("Benchmark inputs changed during measurement")
    aggregates: dict[str, dict[str, float] | None] = {}
    for key in ("elapsed_seconds", "effective_processing_fps", "processing_realtime_factor",
                "peak_rss_bytes", "cpu_seconds", "output_bytes"):
        values = [run["metrics"].get(key) for run in runs]
        if all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
            aggregates[key] = {"min": min(values), "median": statistics.median(values), "max": max(values)}
        else:
            aggregates[key] = None
    report = {
        "format": "gil-runtime-benchmark",
        "version": 1,
        "inputs": {
            "source_sha256": source_hash, "catalog_sha256": catalog_hash,
            "visual_index_sha256": index_hash, "catalog": catalog.summary(),
            "analysis_fps": fps, "repeats": repeats, "proof_reports": proof,
            "replay_schema_version": schema_version,
            "expected_matches": expected_matches,
            "gil_version": __version__, "python": sys.version.split()[0],
            "platform": platform.platform(), "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "dependencies": {name: version(name) for name in (
                "numpy", "Pillow", "scipy", "opencv-python-headless", "rfc8785")},
        },
        "measurement_scope": {
            "peak_rss_bytes": "fresh Python logger process lifetime peak; excludes FFmpeg",
            "cpu_seconds": "Python logger CPU time; excludes FFmpeg",
            "elapsed_seconds": "logger wall time including decode and output",
            "output_bytes": "retained output size excluding benchmark diagnostics",
        },
        "policy": policy,
        "runs": runs,
        "aggregates": aggregates,
        "failures": failures,
        "passed": not failures,
    }
    _write(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Internal runtime benchmark worker")
    parser.add_argument("source", type=Path)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("fps", type=float)
    parser.add_argument("--proof", action="store_true")
    parser.add_argument("--replay-version", type=int, choices=(3, 4), default=3)
    args = parser.parse_args()
    _worker(args.source, args.catalog, args.output, args.fps, args.proof, args.replay_version)
