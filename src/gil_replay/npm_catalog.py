"""Build from an installed npm package and check its published version."""
from __future__ import annotations

import json
import os
import re
import subprocess
import warnings
from functools import lru_cache
from pathlib import Path
from urllib.request import Request, urlopen

PACKAGE = "@gi-tcg/static-data"
REGISTRY_URL = "https://registry.npmjs.org/@gi-tcg%2fstatic-data/latest"

_EXPORT = """
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const root = path.resolve(process.argv[1]);
const meta = JSON.parse(fs.readFileSync(path.join(root, 'package.json'), 'utf8'));
if (meta.name !== '@gi-tcg/static-data') throw Error('Unexpected npm package');
const entry = meta.exports?.['.']?.import || meta.module || './dist/index.js';
const data = await import(pathToFileURL(path.resolve(root, entry)));
process.stdout.write(JSON.stringify({version: meta.version, characters: data.characters,
  action_cards: data.actionCards, entities: data.entities, keywords: data.keywords}));
"""


def export_npm_package(package_dir: Path) -> dict:
    result = subprocess.run(
        ["node", "--input-type=module", "-e", _EXPORT, str(package_dir.resolve())],
        check=True, capture_output=True, text=True, encoding="utf-8", timeout=60,
    )
    payload = json.loads(result.stdout)
    if not isinstance(payload.get("version"), str) or any(
        not isinstance(payload.get(key), list) for key in ("characters", "action_cards")
    ):
        raise ValueError("Invalid npm catalog export")
    return payload


def _version_key(version: str) -> tuple:
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?", version)
    if not match:
        raise ValueError("Invalid npm version")
    major, minor, patch, prerelease = match.groups()
    parts = tuple((0, int(p)) if p.isdigit() else (1, p) for p in (prerelease or "").split("."))
    return int(major), int(minor), int(patch), prerelease is None, parts


@lru_cache(maxsize=1)
def published_version() -> str:
    request = Request(REGISTRY_URL, headers={"User-Agent": "GIL-catalog-version-check"})
    with urlopen(request, timeout=2.0) as response:
        return str(json.load(response)["version"])


@lru_cache(maxsize=16)
def check_npm_version(manifest_path: Path) -> None:
    """Warn once per process. Offline operation always remains available."""
    if os.environ.get("GIL_CATALOG_OFFLINE", "").lower() in {"1", "true", "yes"} or (
        os.environ.get("GIL_CATALOG_NPM_CHECK", "1").lower() in {"0", "false", "no"}
    ):
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source = manifest.get("source", {})
        package = source.get("npm_package")
        if package:
            installed = package.get("version")
        elif source.get("source") == PACKAGE:
            installed = source.get("package_version") if source.get("package_version_verified") else None
        else:
            return
        latest = published_version()
        latest_key = _version_key(latest)
        if not installed:
            warnings.warn(f"GIL: версия снимка {PACKAGE} неизвестна; последняя npm {latest}. "
                          "Пересоберите каталог из закреплённой версии пакета.", stacklevel=2)
        elif _version_key(installed) < latest_key:
            warnings.warn(f"GIL: каталог {PACKAGE} {installed} устарел, доступна {latest}. "
                          "Пересоберите каталог.", stacklevel=2)
    except (OSError, ValueError, KeyError, TypeError):
        warnings.warn("GIL: не удалось проверить версию каталога в npm. "
                      "Используется локальный снимок.", stacklevel=2)
