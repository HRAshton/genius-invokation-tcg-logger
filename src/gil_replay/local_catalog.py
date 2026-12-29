"""Access the local GIL catalog snapshot without importing the host project.

The source-checkout snapshot is kept outside the Python distribution because
its artwork has separate provenance. Installed packages can use an explicitly
configured directory or GIL's normal downloaded catalog.
"""
from functools import lru_cache
import json
import os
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


def _read_json(name):
    path = snapshot_directory() / name
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CatalogError(f"Cannot read local catalog {path}: {error}") from error


@lru_cache(maxsize=1)
def action_rows():
    return {int(row["id"]): row for row in _read_json("action_cards.json")}


@lru_cache(maxsize=1)
def character_rows():
    return {int(row["id"]): row for row in _read_json("characters.json")}


def provenance():
    return _read_json("provenance.json")


@lru_cache(maxsize=3)
def bgr_templates(kind):
    """Compatibility access to the snapshot's OpenCV-order reference arrays."""
    files = {"cards": "card_faces.npz", "characters": "character_faces.npz",
             "icons": "character_icons.npz"}
    if kind not in files:
        raise ValueError("Unknown template kind")
    path = snapshot_directory() / files[kind]
    try:
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    except (OSError, ValueError) as error:
        raise CatalogError(f"Cannot read local templates {path}: {error}") from error


@lru_cache(maxsize=3)
def rgb_templates(kind):
    return {key: image[..., ::-1].copy() for key, image in bgr_templates(kind).items()}
