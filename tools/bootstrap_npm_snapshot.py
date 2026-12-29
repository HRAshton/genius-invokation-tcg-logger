"""Build a new snapshot from npm and download its reference artwork explicitly."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gil_replay.atomic_files import atomic_write_bytes
from gil_replay.catalog_adapter import build_catalog_from_static_payloads
from gil_replay.catalog_fetch import _artwork_features, _request_bytes, _write_templates_atomic
from gil_replay.npm_catalog import export_npm_package

ENDPOINT = "https://static-data.piovium.org/api/v4"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory to create")
    parser.add_argument("--endpoint", default=ENDPOINT)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise ValueError("Output must be a new directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = export_npm_package(args.package)
    manifest = build_catalog_from_static_payloads(
        payload["characters"], payload["action_cards"], revision="bootstrap", endpoint=args.endpoint
    )
    assets = {x["image_asset"] for x in manifest["cards"] + manifest["characters"]}
    icons = {str(x["id"]): x["icon"] for x in payload["characters"] if x.get("icon")}
    assets.update(icons.values())

    def fetch(asset):
        url = f"{args.endpoint.rstrip('/')}/image/raw/{quote(asset, safe='')}"
        return asset, _request_bytes(url, timeout=12, retries=2)

    with ThreadPoolExecutor(max_workers=16) as pool:
        images = dict(pool.map(fetch, sorted(assets)))

    def bgr(asset):
        with Image.open(BytesIO(images[asset])) as image:
            return np.asarray(image.convert("RGB"))[:, :, ::-1].copy()

    entities = []
    for kind, collection in (("card", manifest["cards"]), ("character", manifest["characters"])):
        for item in collection:
            feature = _artwork_features(images[item["image_asset"]])
            item.update(image_sha256=feature.sha256, visual_hash=feature.visual_hashes["full"],
                        visual_hashes=feature.visual_hashes)
            entities.append((kind, item["id"], item["names"]["en"], feature))
    with TemporaryDirectory(dir=out.parent) as temporary:
        stage = Path(temporary) / "snapshot"
        stage.mkdir()
        np.savez_compressed(stage / "card_faces.npz", **{
            x["image_asset"]: bgr(x["image_asset"]) for x in manifest["cards"]
        })
        np.savez_compressed(stage / "character_faces.npz", **{
            x["id"]: bgr(x["image_asset"]) for x in manifest["characters"]
        })
        np.savez_compressed(stage / "character_icons.npz", **{k: bgr(v) for k, v in icons.items()})
        _write_templates_atomic(stage / "snapshot.templates.npz", entities)
        manifest["visual_index"] = {
            "format": "numpy-npz", "version": 1, "path": "snapshot.templates.npz",
            "profiles": ["full", "inner", "top"], "indexed_entities": len(entities),
            "source_images_retained": True,
        }
        (stage / "snapshot.catalog.json").write_text(json.dumps(manifest), encoding="utf-8")
        (stage / "provenance.json").write_text(json.dumps({
            "catalog": {"artwork_endpoint": args.endpoint},
            "registry": {"note": "Executable rules are maintained separately."},
        }), encoding="utf-8")
        env = {**os.environ, "GIL_LOCAL_CATALOG_DIR": str(stage)}
        subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("build_npm_snapshot.py")),
                        str(args.package.resolve())], env=env, check=True)
        out.mkdir()
        for name in ("card_faces.npz", "character_faces.npz", "character_icons.npz",
                     "snapshot.templates.npz", "npm-export.json", "action_cards.json",
                     "characters.json", "provenance.json", "snapshot.catalog.json"):
            atomic_write_bytes(out / name, (stage / name).read_bytes())


if __name__ == "__main__":
    main()
