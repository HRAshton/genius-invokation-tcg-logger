from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from PIL import Image

from .atomic_files import atomic_write_bytes
from .auto import build_auto_bundle
from .benchmark import run_benchmark
from .calibration import load_calibration_profiles
from .canonical import strict_json_loads
from .catalog import (
    DEFAULT_CATALOG_CACHE_DIR,
    CardCatalog,
    build_catalog_from_genshin_db,
    build_catalog_manifest_from_upstream,
    resolve_default_catalog,
)
from .catalog_fetch import resolve_catalog_endpoint, synchronize_current_catalog
from .evaluation import evaluate_dataset, load_annotations
from .journal import JournalError, recover_journal
from .ledger import verify_bundle
from .media import extract_frame, frame_filename, probe_video, sample_times
from .observation_trace import read_trace
from .proof import build_proof_package, verify_proof_package
from .raw_catalog import adapt_raw_catalog
from .report import build_report, load_timeline, timeline_times
from .runtime_benchmark import run_runtime_benchmark
from .stream import BoundaryConfig, run_stream_logger
from .visual_identity import CatalogVisualMatcher, difference_hash


def inspect_video(args: argparse.Namespace) -> int:
    video = Path(args.video).resolve()
    if not video.is_file():
        raise FileNotFoundError(video)

    output = Path(args.out).resolve()
    frames_dir = output / "frames"
    output.mkdir(parents=True, exist_ok=True)

    timeline = load_timeline(Path(args.timeline).resolve() if args.timeline else None)
    metadata = probe_video(video)
    timestamps = sample_times(
        metadata["duration_seconds"],
        args.interval,
        timeline_times(timeline),
    )

    frames: list[tuple[float, Path]] = []
    for timestamp in timestamps:
        destination = frames_dir / frame_filename(timestamp)
        extract_frame(video, timestamp, destination, redact=not args.no_redact)
        frames.append((timestamp, destination.relative_to(output)))

    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output / "timeline.json").write_text(
        json.dumps(timeline, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    build_report(
        output / "report.html",
        metadata,
        timeline,
        frames,
        redacted=not args.no_redact,
    )
    print(output / "report.html")
    return 0


def _read_json(path: str) -> dict:
    return strict_json_loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: str, value: dict) -> Path:
    destination = Path(path).resolve()
    atomic_write_bytes(
        destination, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    )
    return destination


def _read_json_source(source: str) -> dict | list:
    if source.startswith(("http://", "https://")):
        try:
            with urlopen(source, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except URLError as error:
            raise RuntimeError(f"Cannot read upstream catalog source {source}: {error}") from error
    return json.loads(Path(source).read_text(encoding="utf-8"))


def auto_log_video(args: argparse.Namespace) -> int:
    try:
        profiles = _calibration_from_args(args)
    except (OSError, ValueError) as error:
        print(f"Invalid observation profile: {error}", file=sys.stderr)
        return 2
    catalog = (
        resolve_default_catalog()
        if not args.catalog
        else CardCatalog.load(Path(args.catalog).resolve())
    )
    bundle = build_auto_bundle(
        Path(args.video).resolve(),
        observer_id=args.observer_id,
        opponent_id=args.opponent_id,
        match_id=args.match_id,
        fps=args.analysis_fps,
        catalog=catalog,
        profiles=profiles,
    )
    verification = verify_bundle(bundle)
    if not verification["valid"]:
        raise RuntimeError(
            "Generated log failed self-verification: " + "; ".join(verification["errors"])
        )
    destination = Path(args.out).resolve()
    atomic_write_bytes(destination, (json.dumps(bundle, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
                       overwrite=False)
    print(destination)
    return 0


def verify_log(args: argparse.Namespace) -> int:
    try:
        catalog = CardCatalog.load(Path(args.catalog)) if args.catalog else None
        result = verify_bundle(_read_json(args.log), catalog=catalog)
    except (OSError, ValueError, RecursionError) as error:
        result = {"valid": False, "errors": [str(error)], "final_state": None}
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["valid"] else 1


def evaluate_logs(args: argparse.Namespace) -> int:
    result = evaluate_dataset(
        load_annotations(Path(args.annotations)),
        Path(args.bundles),
        source_root=Path(args.sources) if args.sources else None,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    return 0 if result["valid"] else 1


def benchmark_command(args: argparse.Namespace) -> int:
    try:
        report = run_benchmark(
            Path(args.annotations), Path(args.sources), Path(args.catalog), Path(args.out),
            fps=args.analysis_fps, policy_path=Path(args.policy) if args.policy else None,
            profiles=_calibration_from_args(args),
        )
    except (OSError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    return 0 if report["passed"] else 1


def runtime_benchmark_command(args: argparse.Namespace) -> int:
    try:
        report = run_runtime_benchmark(
            Path(args.video), Path(args.catalog), Path(args.out),
            expected_sha256=args.source_sha256, expected_matches=args.expected_matches,
            fps=args.analysis_fps, repeats=args.repeats, proof=args.proof,
            policy_path=Path(args.policy) if args.policy else None,
        )
    except (OSError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    return 0 if report["passed"] else 1


def proof_report(args: argparse.Namespace) -> int:
    output = Path(args.out).resolve()
    manifest = build_proof_package(
        Path(args.log),
        Path(args.video),
        output,
        redact=not args.no_redact,
    )
    print(
        json.dumps(
            {
                "report": str(output / "report.html"),
                "manifest": str(output / "manifest.json"),
                "frames": len(manifest["frames"]),
                "source_sha256": manifest["source"]["sha256"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def verify_proof(args: argparse.Namespace) -> int:
    result = verify_proof_package(
        Path(args.report_dir),
        Path(args.video) if args.video else None,
    )
    printable = {key: value for key, value in result.items() if key != "manifest"}
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    return 0 if result["valid"] else 1


def _calibration_from_args(args: argparse.Namespace):
    return load_calibration_profiles(item=args.item_profile, observation=args.observation_profile,
                                     aura=args.aura_profile, combat=args.combat_profile)


def _add_calibration_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--item-profile", type=Path, help="Local character item calibration")
    parser.add_argument("--observation-profile", type=Path, help="Local field and panel calibration")
    parser.add_argument("--aura-profile", type=Path, help="Local complete aura-strip calibration")
    parser.add_argument("--combat-profile", type=Path, help="Local combat indicator calibration")


def stream_log(args: argparse.Namespace) -> int:

    try:
        profiles = _calibration_from_args(args)
    except (OSError, ValueError) as error:
        print(f"Invalid observation profile: {error}", file=sys.stderr)
        return 2
    catalog = None
    if args.catalog:
        catalog = CardCatalog.load(Path(args.catalog).resolve())
    else:
        catalog = resolve_default_catalog()
    result = run_stream_logger(
        args.source,
        Path(args.out).resolve(),
        observer_id=args.observer_id,
        opponent_id=args.opponent_id,
        fps=args.analysis_fps,
        realtime=args.realtime,
        inactivity_timeout=args.inactivity_timeout,
        catalog=catalog,
        proof_reports=not args.no_proof_report,
        spatial_log=args.spatial_log,
        trace_level=args.trace_level,
        **(profiles.stream_kwargs() if profiles else {}),
        boundary_config=BoundaryConfig(
            enter_score=args.enter_score,
            exit_score=args.exit_score,
            enter_ms=args.enter_ms,
            exit_ms=args.exit_ms,
        ),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 2 if result.get("proof_failures") else 0


def trace_command(args: argparse.Namespace) -> int:
    for record in read_trace(Path(args.trace), kinds=set(args.kind) if args.kind else None,
                             start_ms=args.start_ms, end_ms=args.end_ms):
        if args.object and args.object not in json.dumps(record, ensure_ascii=False):
            continue
        if args.format == "jsonl":
            print(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
        else:
            detail = {k: v for k, v in record.items()
                      if k not in {"schema_version", "match_id", "id", "seq", "kind", "at_ms"}}
            print(f"{record['at_ms']:>9} ms  {record['kind']:<22} "
                  f"{json.dumps(detail, ensure_ascii=False, separators=(',', ':'))}")
    return 0


def recover_journal_command(args: argparse.Namespace) -> int:
    source = Path(args.journal).resolve()
    destination = Path(args.out).resolve()
    if source == destination or destination.exists():
        print("Recovery requires a new output path distinct from the journal", file=sys.stderr)
        return 1
    try:
        result = recover_journal(source)
        atomic_write_bytes(
            destination, (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        )
    except (OSError, JournalError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(destination)
    return 0


def check_catalog(args: argparse.Namespace) -> int:
    catalog = CardCatalog.load(Path(args.catalog).resolve())
    print(json.dumps(catalog.summary(), indent=2, ensure_ascii=False))
    return 0


def adapt_catalog_command(args: argparse.Namespace) -> int:
    destination = adapt_raw_catalog(Path(args.input).resolve(), Path(args.out).resolve())
    print(destination)
    return 0


def catalog_info(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else None
    catalog = resolve_default_catalog(cache_dir=cache_dir)
    summary = catalog.summary()
    summary.update(
        {
            "catalog_path": str(catalog.source_path),
            "visual_index_path": (
                str(catalog.visual_index_path) if catalog.visual_index_path is not None else None
            ),
        }
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def refresh_catalog_command(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else DEFAULT_CATALOG_CACHE_DIR
    destination = cache_dir / "latest.catalog.json"
    last_artwork = 0

    def progress(stage: str, completed: int, total: int) -> None:
        nonlocal last_artwork
        if stage == "artwork":
            if completed != total and completed - last_artwork < 25:
                return
            last_artwork = completed
        print(f"catalog {stage}: {completed}/{total}", file=sys.stderr, flush=True)

    synchronize_current_catalog(destination, endpoint=args.endpoint, progress=progress)
    catalog = CardCatalog.load(destination)
    print(
        json.dumps(
            {
                **catalog.summary(),
                "catalog_path": str(destination),
                "visual_index_path": str(catalog.visual_index_path),
                "endpoint": resolve_catalog_endpoint(args.endpoint),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def import_catalog(args: argparse.Namespace) -> int:
    payload = _read_json_source(args.input)
    if isinstance(payload, dict) and "items" in payload:
        items = payload["items"]
    elif isinstance(payload, list):
        items = payload
    else:
        raise RuntimeError("Upstream catalog input must be a list or an object with items")
    manifest = build_catalog_manifest_from_upstream(
        list(items),
        catalog_id=args.catalog_id,
        game_version=args.game_version,
        revision=args.revision,
        source={
            "name": args.source_name,
            "url": args.source_url,
            "license": args.source_license,
        },
    )
    destination = _write_json(args.out, manifest)
    print(destination)
    return 0


def build_current_catalog(args: argparse.Namespace) -> int:
    root = Path(args.genshin_db).resolve()
    english = root / "src" / "data" / "English"
    action_dir = english / "tcgactioncards"
    character_dir = english / "tcgcharactercards"
    image_dir = root / "src" / "data" / "image"
    required = [action_dir, character_dir]
    if any(not path.is_dir() for path in required):
        raise FileNotFoundError(
            "Expected current genshin-db English TCG directories under " + str(root)
        )

    digest = hashlib.sha256()

    def load_directory(directory: Path) -> list[dict]:
        result: list[dict] = []
        for path in sorted(directory.glob("*.json")):
            digest.update(path.relative_to(root).as_posix().encode("utf-8"))
            raw = path.read_bytes()
            digest.update(raw)
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise RuntimeError(f"Expected an object in {path}")
            result.append(value)
        return result

    image_assets: dict[str, dict] = {}
    for filename in ("tcgactioncards.json", "tcgcharactercards.json"):
        path = image_dir / filename
        if path.is_file():
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                image_assets.update(value)

    action_cards = load_directory(action_dir)
    character_cards = load_directory(character_dir)
    manifest = build_catalog_from_genshin_db(
        action_cards,
        character_cards,
        revision=digest.hexdigest(),
        image_assets=image_assets,
    )
    if args.artwork_dir:
        artwork_dir = Path(args.artwork_dir).resolve()
        indexed = 0
        for collection in ("cards", "characters", "skills"):
            for entity in manifest[collection]:
                asset = entity.get("image_asset")
                if not asset:
                    continue
                candidates = [
                    artwork_dir / f"{asset}{extension}"
                    for extension in (".png", ".jpg", ".jpeg", ".webp")
                ]
                image_path = next((path for path in candidates if path.is_file()), None)
                if image_path is None:
                    continue
                raw = image_path.read_bytes()
                entity["image_sha256"] = hashlib.sha256(raw).hexdigest()
                with Image.open(image_path) as image:
                    entity["visual_hash"] = difference_hash(image)
                indexed += 1
        manifest["visual_index"] = {
            "algorithm": "dhash-64",
            "indexed_entities": indexed,
        }
    destination = _write_json(args.out, manifest)
    CardCatalog.load(destination)
    print(destination)
    return 0


def visual_match(args: argparse.Namespace) -> int:
    catalog = CardCatalog.load(Path(args.catalog).resolve())
    matcher = CatalogVisualMatcher(catalog)
    with Image.open(Path(args.image).resolve()) as image:
        match = matcher.match(image, entity_kind=args.kind)
    if match is None:
        print(json.dumps({"matched": False}, indent=2))
        return 2
    print(
        json.dumps(
            {
                "matched": True,
                "entity_id": match.entity_id,
                "entity_kind": match.entity_kind,
                "name_en": match.name_en,
                "distance": match.distance,
                "confidence": match.confidence,
                "catalog_revision": match.catalog_revision,
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gil-logger")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Build a recording diagnostic report")
    inspect_parser.add_argument("video", help="Path to an MKV or MP4 recording")
    inspect_parser.add_argument("--out", required=True, help="Output directory")
    inspect_parser.add_argument("--timeline", help="Optional JSON timeline annotations")
    inspect_parser.add_argument(
        "--interval", type=float, default=10.0, help="Frame sampling interval"
    )
    inspect_parser.add_argument(
        "--no-redact",
        action="store_true",
        help="Keep player-identifying regions in diagnostic thumbnails",
    )
    inspect_parser.set_defaults(handler=inspect_video)

    auto_parser = subparsers.add_parser(
        "auto-log", help="Build a video-free one-sided log automatically"
    )
    auto_parser.add_argument("video", help="Path to an MKV or MP4 recording")
    auto_parser.add_argument("--out", required=True, help="Destination .gil.json file")
    auto_parser.add_argument("--observer-id", default="player", help="Stable global player ID")
    auto_parser.add_argument("--opponent-id", default="opponent", help="Stable global opponent ID")
    auto_parser.add_argument(
        "--match-id", help="Shared match ID; use the same value for both perspectives"
    )
    auto_parser.add_argument("--analysis-fps", type=float, default=4.0)
    auto_parser.add_argument(
        "--catalog", help="Optional validated *.catalog.json pinned into the log"
    )
    _add_calibration_arguments(auto_parser)
    auto_parser.set_defaults(handler=auto_log_video)

    stream_parser = subparsers.add_parser(
        "stream", help="Log uninterrupted TCG matches from a file or live media source"
    )
    stream_parser.add_argument(
        "source",
        help="Local path, direct URL, or Windows desktop capture target such as desktop",
    )
    stream_parser.add_argument("--out", required=True, help="Session output directory")
    stream_parser.add_argument("--observer-id", default="player")
    stream_parser.add_argument("--opponent-id", default="opponent")
    stream_parser.add_argument("--analysis-fps", type=float, default=4.0)
    stream_parser.add_argument(
        "--catalog", help="Optional validated *.catalog.json pinned into every match log"
    )
    stream_parser.add_argument(
        "--realtime",
        action="store_true",
        help="Throttle local recordings to wall-clock speed for capture-loop testing",
    )
    stream_parser.add_argument(
        "--no-proof-report",
        action="store_true",
        help="Do not retain key redacted frames or build HTML proof packages",
    )
    stream_parser.add_argument("--spatial-log", action="store_true",
                               help="Write per-frame spatial evidence and ledger links")
    stream_parser.add_argument("--trace-level", choices=("normal", "detailed", "debug"),
                               default="normal", help="Optional companion observation trace")
    _add_calibration_arguments(stream_parser)
    stream_parser.add_argument("--inactivity-timeout", type=float,
                               help="Seconds without a decoded frame; 0 disables (live default: 30)")
    stream_parser.add_argument("--enter-score", type=float, default=0.65)
    stream_parser.add_argument("--exit-score", type=float, default=0.38)
    stream_parser.add_argument("--enter-ms", type=int, default=1000)
    stream_parser.add_argument("--exit-ms", type=int, default=4000)
    stream_parser.set_defaults(handler=stream_log)

    verify_parser = subparsers.add_parser("verify", help="Verify seals, evidence and state")
    verify_parser.add_argument("log", help="Path to a .gil.json log")
    verify_parser.add_argument("--catalog", help="Check card-play records against this pinned catalog")
    verify_parser.set_defaults(handler=verify_log)

    recovery_parser = subparsers.add_parser(
        "journal-recover", help="Recover complete logs and explicitly incomplete journal prefixes"
    )
    recovery_parser.add_argument("journal", help="Path to a session NDJSON journal")
    recovery_parser.add_argument("--out", required=True, help="New recovery JSON report")
    recovery_parser.set_defaults(handler=recover_journal_command)

    trace_parser = subparsers.add_parser("trace", help="Read a companion observation trace")
    trace_parser.add_argument("trace")
    trace_parser.add_argument("--kind", action="append", help="Record kind, repeatable")
    trace_parser.add_argument("--start-ms", type=int)
    trace_parser.add_argument("--end-ms", type=int)
    trace_parser.add_argument("--object", help="Match a literal object or side identifier")
    trace_parser.add_argument("--format", choices=("text", "jsonl"), default="text")
    trace_parser.set_defaults(handler=trace_command)

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Compare sealed bundles with a versioned golden annotation dataset"
    )
    evaluate_parser.add_argument("annotations", help="Versioned annotation JSON file")
    evaluate_parser.add_argument("bundles", help="Root containing the annotated bundle paths")
    evaluate_parser.add_argument(
        "--sources", help="Optional source root; verifies every pinned recording SHA-256"
    )
    evaluate_parser.set_defaults(handler=evaluate_logs)

    benchmark_parser = subparsers.add_parser(
        "benchmark", help="Run pinned annotated recordings through the recognition pipeline"
    )
    benchmark_parser.add_argument("annotations", help="Versioned annotation JSON")
    benchmark_parser.add_argument("--sources", required=True, help="Recording root")
    benchmark_parser.add_argument("--catalog", required=True, help="Explicit pinned catalog manifest")
    benchmark_parser.add_argument("--out", required=True, help="New benchmark output directory")
    benchmark_parser.add_argument("--analysis-fps", type=float, default=4.0)
    benchmark_parser.add_argument("--policy", help="Versioned metric acceptance policy JSON")
    _add_calibration_arguments(benchmark_parser)
    benchmark_parser.set_defaults(handler=benchmark_command)

    runtime_parser = subparsers.add_parser(
        "benchmark-runtime", help="Measure repeated offline logger runs in fresh processes"
    )
    runtime_parser.add_argument("video", help="Local recording")
    runtime_parser.add_argument("--source-sha256", required=True)
    runtime_parser.add_argument("--expected-matches", required=True, type=int)
    runtime_parser.add_argument("--catalog", required=True)
    runtime_parser.add_argument("--out", required=True, help="New output directory")
    runtime_parser.add_argument("--analysis-fps", type=float, default=4.0)
    runtime_parser.add_argument("--repeats", type=int, default=3)
    runtime_parser.add_argument("--proof", action="store_true", help="Include proof generation")
    runtime_parser.add_argument("--policy", help="Versioned runtime acceptance policy")
    runtime_parser.set_defaults(handler=runtime_benchmark_command)

    proof_parser = subparsers.add_parser(
        "proof-report", help="Build a portable HTML report with key evidence frames"
    )
    proof_parser.add_argument("log", help="Path to a finished .gil.json log")
    proof_parser.add_argument(
        "--video", required=True, help="Source MKV/MP4 used to create the log"
    )
    proof_parser.add_argument("--out", required=True, help="Destination report directory")
    proof_parser.add_argument(
        "--no-redact",
        action="store_true",
        help="Keep player-identifying regions in proof frames",
    )
    proof_parser.set_defaults(handler=proof_report)

    proof_verify_parser = subparsers.add_parser(
        "proof-verify", help="Verify the HTML proof package and optional source video"
    )
    proof_verify_parser.add_argument("report_dir", help="Directory containing manifest.json")
    proof_verify_parser.add_argument(
        "--video", help="Optional original video; verifies its SHA-256 against the manifest"
    )
    proof_verify_parser.set_defaults(handler=verify_proof)

    catalog_parser = subparsers.add_parser(
        "catalog-check", help="Validate a versioned external card catalog"
    )
    catalog_parser.add_argument("catalog", help="Path to a *.catalog.json manifest")
    catalog_parser.set_defaults(handler=check_catalog)

    catalog_info_parser = subparsers.add_parser(
        "catalog-info",
        help="Show the cached current English catalog and build it automatically if absent",
    )
    catalog_info_parser.add_argument(
        "--cache-dir", help="Optional catalog cache directory override"
    )
    catalog_info_parser.set_defaults(handler=catalog_info)

    catalog_refresh_parser = subparsers.add_parser(
        "catalog-refresh",
        help="Download and atomically rebuild the current English catalog",
    )
    catalog_refresh_parser.add_argument(
        "--cache-dir", help="Optional catalog cache directory override"
    )
    catalog_refresh_parser.add_argument(
        "--endpoint", help="Optional current static-data API endpoint override"
    )
    catalog_refresh_parser.set_defaults(handler=refresh_catalog_command)

    adapt_parser = subparsers.add_parser(
        "catalog-adapt-raw", help="Rebuild a catalog from a saved raw bundle without network access"
    )
    adapt_parser.add_argument("input", help="Path to a *.raw.json bundle")
    adapt_parser.add_argument("--out", required=True, help="Destination *.catalog.json file")
    adapt_parser.set_defaults(handler=adapt_catalog_command)

    import_parser = subparsers.add_parser(
        "catalog-import", help="Normalize upstream card JSON into a pinned local catalog"
    )
    import_parser.add_argument("input", help="Path or URL to upstream card JSON")
    import_parser.add_argument("--out", required=True, help="Destination *.catalog.json file")
    import_parser.add_argument("--catalog-id", required=True, help="Stable catalog identifier")
    import_parser.add_argument(
        "--game-version",
        default="current",
        help="Catalog version label (default: current; normal logging needs no version flag)",
    )
    import_parser.add_argument("--revision", required=True, help="Pinned upstream revision")
    import_parser.add_argument(
        "--source-name",
        default="theBowja/genshin-db",
        help="Human-readable upstream source name",
    )
    import_parser.add_argument(
        "--source-url",
        default="https://github.com/theBowja/genshin-db",
        help="Upstream repository or API URL",
    )
    import_parser.add_argument(
        "--source-license",
        default=None,
        help="Optional upstream license or provenance note",
    )
    import_parser.set_defaults(handler=import_catalog)

    current_parser = subparsers.add_parser(
        "catalog-build-current",
        help="Build the current English TCG catalog from a genshin-db checkout",
    )
    current_parser.add_argument("genshin_db", help="Path to the current genshin-db checkout")
    current_parser.add_argument("--out", required=True, help="Destination *.catalog.json file")
    current_parser.add_argument(
        "--artwork-dir",
        help="Optional directory of public card/portrait assets named by genshin-db asset key",
    )
    current_parser.set_defaults(handler=build_current_catalog)

    match_parser = subparsers.add_parser(
        "visual-match", help="Identify one artwork crop using a pinned catalog visual index"
    )
    match_parser.add_argument("image", help="Normalized card, portrait, or skill image")
    match_parser.add_argument("--catalog", required=True, help="Indexed current catalog")
    match_parser.add_argument(
        "--kind", choices=("card", "character", "skill"), help="Optional entity type filter"
    )
    match_parser.set_defaults(handler=visual_match)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Only recognition commands need an optional npm freshness warning.
    # Default catalog selection performs its own check for a local snapshot.
    if args.command in {"auto-log", "stream"} and args.catalog:
        from .npm_catalog import check_npm_version

        manifest = Path(args.catalog).resolve()
        if manifest.is_file():
            check_npm_version(manifest)
    return args.handler(args)
