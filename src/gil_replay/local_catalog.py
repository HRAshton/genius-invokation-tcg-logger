"""Access the local GIL catalog snapshot without importing the host project.

The source-checkout snapshot is kept outside the Python distribution because
its artwork has separate provenance. Installed packages can use an explicitly
configured directory or GIL's normal downloaded catalog.
"""
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .catalog import CardCatalog, CatalogError


def snapshot_directory() -> Path:
    configured = os.environ.get("GIL_LOCAL_CATALOG_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[2] / "catalog" / "local-snapshot"


def snapshot_manifest() -> Path:
    return snapshot_directory() / "snapshot.catalog.json"


def load_snapshot() -> CardCatalog:
    return CardCatalog.load(snapshot_manifest())


def _file_key(path: Path) -> tuple[Path, int, int, int, int]:
    """Invalidate cached references when a snapshot file is replaced or updated."""
    try:
        stat = path.stat()
    except OSError as error:
        raise CatalogError(f"Cannot read local catalog {path}: {error}") from error
    return path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError) as error:
        raise CatalogError(f"Cannot read local catalog {path}: {error}") from error


@lru_cache(maxsize=4)
def _rows(key):
    return {int(row["id"]): row for row in _read_json(key[0])}


def action_rows():
    return _rows(_file_key(snapshot_directory() / "action_cards.json"))


def character_rows():
    return _rows(_file_key(snapshot_directory() / "characters.json"))


def provenance():
    return _read_json(snapshot_directory() / "provenance.json")


def _template_key(kind):
    files = {"cards": "card_faces.npz", "characters": "character_faces.npz",
             "icons": "character_icons.npz"}
    if kind not in files:
        raise ValueError("Unknown template kind")
    return _file_key(snapshot_directory() / files[kind])


@lru_cache(maxsize=3)
def _bgr_templates(key):
    path = key[0]
    try:
        with np.load(path, allow_pickle=False) as data:
            return {name: data[name] for name in data.files}
    except (OSError, ValueError) as error:
        raise CatalogError(f"Cannot read local templates {path}: {error}") from error


def bgr_templates(kind):
    """Compatibility access to the snapshot's OpenCV-order reference arrays."""
    return _bgr_templates(_template_key(kind))


@lru_cache(maxsize=3)
def _rgb_templates(key):
    return {name: image[..., ::-1].copy() for name, image in _bgr_templates(key).items()}


def rgb_templates(kind):
    return _rgb_templates(_template_key(kind))


# Preserve the cache-clear hooks used by callers of the previous cached API.
action_rows.cache_clear = _rows.cache_clear  # type: ignore[attr-defined]
character_rows.cache_clear = _rows.cache_clear  # type: ignore[attr-defined]
bgr_templates.cache_clear = _bgr_templates.cache_clear  # type: ignore[attr-defined]
rgb_templates.cache_clear = _rgb_templates.cache_clear  # type: ignore[attr-defined]
