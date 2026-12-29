from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeoutError
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from .atomic_files import atomic_output, atomic_write_bytes
from .catalog import CatalogError
from .catalog_adapter import build_catalog_from_static_payloads

DEFAULT_CATALOG_ENDPOINT = "https://static-data.piovium.org/api/v4"
CATALOG_ENDPOINT_ENV = "GIL_CATALOG_ENDPOINT"
DEFAULT_REQUEST_TIMEOUT_SECONDS = 12.0
DEFAULT_DOWNLOAD_DEADLINE_SECONDS = 10 * 60.0
# The API's documented static-card routes use Chinese metadata requests.  They
# still contain the canonical ``englishName`` field that we keep in the logger
# catalog; requesting a non-existent EN route makes a first run hang or fail.
CATALOG_LOCALE = "CHS"
FULL_TEMPLATE_SIZE = (42, 72)
INNER_TEMPLATE_SIZE = (32, 56)
TOP_TEMPLATE_SIZE = (56, 24)
LOCK_STALE_SECONDS = 30 * 60
LOCK_WAIT_SECONDS = 10 * 60
ProgressCallback = Callable[[str, int, int], None]


class CatalogFetchError(CatalogError):
    """Raised when the current external catalog cannot be built safely."""


@dataclass(frozen=True)
class _ArtworkFeatures:
    sha256: str
    full: np.ndarray
    inner: np.ndarray
    top: np.ndarray
    visual_hashes: dict[str, str]


def resolve_catalog_endpoint(endpoint: str | None = None) -> str:
    return (endpoint or os.environ.get(CATALOG_ENDPOINT_ENV) or DEFAULT_CATALOG_ENDPOINT).rstrip(
        "/"
    )


def _request_bytes(url: str, *, timeout: float, retries: int = 3) -> bytes:
    last_error: Exception | None = None
    request = Request(url, headers={"User-Agent": "gil-replay/1.0.0rc1 catalog-bootstrap"})
    for attempt in range(retries):
        try:
            with urlopen(request, timeout=timeout) as response:
                return response.read()
        except Exception as error:  # urllib exposes several transport exception types
            last_error = error
            if attempt + 1 < retries:
                time.sleep(0.25 * (attempt + 1))
    raise CatalogFetchError(f"Cannot fetch {url}: {last_error}") from last_error


def _request_json(url: str, *, timeout: float) -> tuple[list[dict[str, Any]], bytes]:
    raw = _request_bytes(url, timeout=timeout)
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise CatalogFetchError(f"Invalid JSON from {url}: {error}") from error
    if not isinstance(payload, dict) or payload.get("success") is not True:
        raise CatalogFetchError(f"Catalog endpoint returned an unsuccessful payload: {url}")
    data = payload.get("data")
    if not isinstance(data, list) or any(not isinstance(item, dict) for item in data):
        raise CatalogFetchError(f"Catalog endpoint returned invalid data: {url}")
    return data, raw


def _resize_rgb(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(image.resize(size, Image.Resampling.LANCZOS), dtype=np.uint8)


def _crop_fraction(
    image: Image.Image, left: float, top: float, right: float, bottom: float
) -> Image.Image:
    width, height = image.size
    return image.crop(
        (
            round(left * width),
            round(top * height),
            round(right * width),
            round(bottom * height),
        )
    )


def _difference_hash(image: Image.Image) -> str:
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    values = np.asarray(gray, dtype=np.uint8)
    bits = values[:, 1:] > values[:, :-1]
    return f"{int.from_bytes(np.packbits(bits).tobytes(), 'big'):016x}"


def _artwork_features(raw: bytes) -> _ArtworkFeatures:
    try:
        with Image.open(BytesIO(raw)) as source:
            image = source.convert("RGB")
    except Exception as error:
        raise CatalogFetchError(f"Downloaded card face is not an image: {error}") from error
    inner_image = _crop_fraction(image, 0.08, 0.08, 0.92, 0.92)
    top_image = _crop_fraction(image, 0.02, 0.02, 0.98, 0.34)
    artwork_image = _crop_fraction(image, 0.05, 0.08, 0.95, 0.76)
    return _ArtworkFeatures(
        sha256=hashlib.sha256(raw).hexdigest(),
        full=_resize_rgb(image, FULL_TEMPLATE_SIZE),
        inner=_resize_rgb(inner_image, INNER_TEMPLATE_SIZE),
        top=_resize_rgb(top_image, TOP_TEMPLATE_SIZE),
        visual_hashes={
            "full": _difference_hash(image),
            "inner": _difference_hash(inner_image),
            "top": _difference_hash(top_image),
            "artwork": _difference_hash(artwork_image),
        },
    )


def _download_features(
    endpoint: str,
    assets: list[str],
    *,
    timeout: float,
    workers: int,
    deadline_seconds: float,
    progress: ProgressCallback | None = None,
) -> dict[str, _ArtworkFeatures]:
    def download(asset: str) -> tuple[str, _ArtworkFeatures]:
        url = f"{endpoint}/image/raw/{quote(asset, safe='')}"
        return asset, _artwork_features(_request_bytes(url, timeout=timeout, retries=2))

    result: dict[str, _ArtworkFeatures] = {}
    executor = ThreadPoolExecutor(max_workers=min(32, max(1, workers)))
    futures = {}
    try:
        futures = {executor.submit(download, asset): asset for asset in assets}
        try:
            for completed, future in enumerate(
                as_completed(futures, timeout=max(0.001, deadline_seconds)), start=1
            ):
                asset = futures[future]
                try:
                    key, features = future.result()
                except Exception as error:
                    raise CatalogFetchError(f"Cannot index card face {asset}: {error}") from error
                result[key] = features
                if progress is not None:
                    progress("artwork", completed, len(assets))
        except FuturesTimeoutError as error:
            raise CatalogFetchError(
                f"Catalog artwork download exceeded {deadline_seconds:g} seconds "
                f"({len(result)}/{len(assets)} complete)"
            ) from error
    finally:
        for pending in futures:
            pending.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
    return result


def _existing_catalog_is_valid(destination: Path, templates_path: Path) -> bool:
    try:
        from .catalog import CardCatalog

        catalog = CardCatalog.load(destination)
        if catalog.visual_index_path is None:
            return False
        with np.load(catalog.visual_index_path, allow_pickle=False) as index:
            required = {"ids", "kinds", "names", "full", "inner", "top"}
            if required - set(index.files):
                return False
            count = len(index["ids"])
            return count > 0 and all(len(index[key]) == count for key in required)
    except (CatalogError, OSError, ValueError, KeyError):
        return False


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_bytes(path, (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def _write_templates_atomic(
    path: Path,
    entities: list[tuple[str, str, str, _ArtworkFeatures]],
) -> None:
    with atomic_output(path) as stream:
        np.savez_compressed(
            stream,
            ids=np.asarray([item[1] for item in entities]),
            kinds=np.asarray([item[0] for item in entities]),
            names=np.asarray([item[2] for item in entities]),
            full=np.stack([item[3].full for item in entities]),
            inner=np.stack([item[3].inner for item in entities]),
            top=np.stack([item[3].top for item in entities]),
        )


def _lock_owner_is_dead(lock_path: Path) -> bool:
    """Return whether a well-formed lock belongs to a process that has exited.

    A cancelled catalog download must not make the next normal application run
    wait for the stale-lock timeout.  Invalid or foreign locks remain protected
    by the normal age limit rather than being removed speculatively.
    """
    try:
        pid_text = lock_path.read_text(encoding="ascii").splitlines()[0].strip()
        pid = int(pid_text)
    except (OSError, IndexError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


@contextmanager
def _catalog_lock(destination: Path):
    lock_path = destination.with_suffix(destination.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + LOCK_WAIT_SECONDS
    descriptor: int | None = None
    while descriptor is None:
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.write(descriptor, f"{os.getpid()}\n".encode())
        except FileExistsError:
            if _lock_owner_is_dead(lock_path):
                with suppress(FileNotFoundError):
                    lock_path.unlink()
                continue
            try:
                age_seconds = time.time() - lock_path.stat().st_mtime
            except FileNotFoundError:
                continue
            if age_seconds > LOCK_STALE_SECONDS:
                with suppress(FileNotFoundError):
                    lock_path.unlink()
                continue
            if time.monotonic() >= deadline:
                raise CatalogFetchError(
                    f"Timed out waiting for catalog lock: {lock_path}"
                ) from None
            time.sleep(0.25)
    try:
        yield
    finally:
        os.close(descriptor)
        with suppress(FileNotFoundError):
            lock_path.unlink()


def synchronize_current_catalog(
    destination: Path,
    *,
    endpoint: str | None = None,
    timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    workers: int = 24,
    deadline_seconds: float = DEFAULT_DOWNLOAD_DEADLINE_SECONDS,
    request_json: Callable[[str], tuple[list[dict[str, Any]], bytes]] | None = None,
    feature_loader: Callable[[str], _ArtworkFeatures] | None = None,
    reuse_existing: bool = False,
    progress: ProgressCallback | None = None,
) -> Path:
    """Download current metadata and build a compact external visual index.

    The source card-face files are processed in memory and are not retained.
    Tests may inject metadata and artwork loaders without making network calls.
    """
    templates_path = destination.with_name(
        destination.name.replace(".catalog.json", ".templates.npz")
    )
    with _catalog_lock(destination):
        if reuse_existing and _existing_catalog_is_valid(destination, templates_path):
            return destination
        endpoint = resolve_catalog_endpoint(endpoint)
        if progress is not None:
            progress("metadata", 0, 2)
        load_json = request_json or (lambda url: _request_json(url, timeout=timeout))
        character_url = f"{endpoint}/data/latest/{CATALOG_LOCALE}/characters"
        action_url = f"{endpoint}/data/latest/{CATALOG_LOCALE}/action_cards"
        characters, raw_characters = load_json(character_url)
        if progress is not None:
            progress("metadata", 1, 2)
        action_cards, raw_actions = load_json(action_url)
        if progress is not None:
            progress("metadata", 2, 2)
        revision = hashlib.sha256(raw_characters + b"\0" + raw_actions).hexdigest()
        manifest = build_catalog_from_static_payloads(
            characters,
            action_cards,
            revision=revision,
            endpoint=endpoint,
        )
        if not manifest["cards"]:
            raise CatalogFetchError("Upstream catalog contains no valid action cards")

        assets = sorted(
            {str(item["image_asset"]) for item in [*manifest["cards"], *manifest["characters"]]}
        )
        if feature_loader is None:
            features = _download_features(
                endpoint,
                assets,
                timeout=timeout,
                workers=workers,
                deadline_seconds=deadline_seconds,
                progress=progress,
            )
        else:
            features = {}
            for completed, asset in enumerate(assets, start=1):
                features[asset] = feature_loader(asset)
                if progress is not None:
                    progress("artwork", completed, len(assets))

        entities: list[tuple[str, str, str, _ArtworkFeatures]] = []
        for collection, kind in (
            (manifest["cards"], "card"),
            (manifest["characters"], "character"),
        ):
            for entity in collection:
                item_features = features[str(entity["image_asset"])]
                entity["image_sha256"] = item_features.sha256
                entity["visual_hash"] = item_features.visual_hashes["full"]
                entity["visual_hashes"] = dict(item_features.visual_hashes)
                entities.append(
                    (
                        kind,
                        str(entity["id"]),
                        str(entity["names"]["en"]),
                        item_features,
                    )
                )

        manifest["fetched_at"] = datetime.now(UTC).isoformat()
        from .raw_catalog import decode_response, digest, make_raw_bundle

        if decode_response(raw_characters) != characters or decode_response(raw_actions) != action_cards:
            raise CatalogFetchError("Raw response does not match parsed catalog records")

        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
            staged_index = Path(staging) / "index.npz"
            _write_templates_atomic(staged_index, entities)
            index_digest = digest(staged_index.read_bytes())
            stem = destination.name.removesuffix(".catalog.json")
            index_path = destination.with_name(f"{stem}.{revision[:16]}.{index_digest[:16]}.templates.npz")
            if index_path.exists():
                if digest(index_path.read_bytes()) != index_digest:
                    raise CatalogFetchError("Conflicting content-addressed visual index")
            else:
                atomic_write_bytes(index_path, staged_index.read_bytes())
        manifest["visual_index"] = {
            "format": "numpy-npz",
            "version": 1,
            "path": index_path.name,
            "sha256": index_digest,
            "profiles": ["full", "inner", "top"],
            "indexed_entities": len(entities),
            "source_images_retained": False,
        }
        bundle = make_raw_bundle(raw_characters, raw_actions, endpoint, manifest)
        bundle_digest = digest(json.dumps(bundle, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        raw_path = destination.with_name(f"{stem}.{bundle_digest}.raw.json")
        _write_json_atomic(raw_path, bundle)
        manifest["raw_source"] = {"path": raw_path.name, "format": "gil-piovium-raw-v1"}
        _write_json_atomic(destination, manifest)
        if progress is not None:
            progress("complete", len(entities), len(entities))
    return destination
