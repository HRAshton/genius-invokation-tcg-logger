"""Rebuild the local snapshot from npm, reusing artwork only for matching assets."""
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gil_replay.atomic_files import atomic_write_bytes
from gil_replay.catalog import CardCatalog
from gil_replay.catalog_adapter import build_catalog_from_static_payloads
from gil_replay.local_catalog import snapshot_directory
from gil_replay.npm_catalog import PACKAGE, export_npm_package


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    root = snapshot_directory()
    package = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path(__file__).resolve().parents[1] / "npm/node_modules/@gi-tcg/static-data"
    )
    exported = export_npm_package(package)
    old = json.loads((root / "snapshot.catalog.json").read_text(encoding="utf-8"))
    old_cards = {str(x["id"]): x for x in old["cards"]}
    old_chars = {str(x["id"]): x for x in old["characters"]}
    raw = json.dumps(exported, ensure_ascii=False, sort_keys=True).encode("utf-8")
    revision = hashlib.sha256(raw + (root / "snapshot.templates.npz").read_bytes()).hexdigest()
    manifest = build_catalog_from_static_payloads(
        exported["characters"], exported["action_cards"], revision=revision,
        endpoint="https://www.npmjs.com/package/@gi-tcg/static-data",
    )
    for collection, previous in ((manifest["cards"], old_cards), (manifest["characters"], old_chars)):
        for item in collection:
            prior = previous.get(item["id"])
            if not prior or prior.get("image_asset") != item.get("image_asset"):
                raise ValueError(f"Artwork must be refreshed for {item['id']}")
            for key in ("image_sha256", "visual_hash", "visual_hashes"):
                if key in prior:
                    item[key] = prior[key]
    if set(old_cards) != {x["id"] for x in manifest["cards"]} or set(old_chars) != {
        x["id"] for x in manifest["characters"]
    }:
        raise ValueError("Entity set changed. Rebuild the visual index before publishing.")
    if not all(x.get("visual_hash") for x in manifest["cards"] + manifest["characters"]):
        raise ValueError("Missing visual references")
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    artwork_endpoint = provenance["catalog"].get("artwork_endpoint")
    provenance["catalog"] = {
        "source": PACKAGE, "package_version": exported["version"],
        "package_version_verified": True, "game_version": None,
        "description_locale": "zh-CN", "generator": "build_npm_snapshot.py",
        "raw_export": "npm-export.json",
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "artwork_note": "Reused local reference images after matching asset names and IDs.",
    }
    if artwork_endpoint:
        provenance["catalog"]["artwork_endpoint"] = artwork_endpoint
    manifest["catalog_id"] = "local-gi-tcg-snapshot"
    manifest["source"].update(provenance["catalog"])
    manifest["source"]["name"] = PACKAGE
    manifest["source"]["url"] = "https://www.npmjs.com/package/@gi-tcg/static-data"
    manifest["source"]["npm_package"] = {"name": PACKAGE, "version": exported["version"]}
    manifest["visual_index"] = old["visual_index"]
    # Preserve Gaja's compatibility input shape.
    actions = [
        dict(id=c["id"], name=c.get("englishName") or c.get("name"), type=c.get("type"),
             description=c.get("description") or "", cost=c.get("playCost") or [], art=c["cardFace"])
        for c in exported["action_cards"] if c.get("cardFace") and (c.get("englishName") or c.get("name"))
    ]
    characters = [
        dict(id=c["id"], name=c["englishName"], tags=c["tags"], hp=c.get("hp"),
             energy=c.get("maxEnergy"), art=c.get("cardFace"), icon=c.get("icon"),
             skills=[dict(name=s.get("englishName") or s.get("name"), type=s.get("type"),
                          cost=s.get("playCost"), description=s.get("description"))
                     for s in c.get("skills", []) if not s.get("hidden")])
        for c in exported["characters"] if c.get("englishName") and c.get("tags")
    ]
    with TemporaryDirectory(dir=root) as temporary:
        stage = Path(temporary)
        for name, value in (("action_cards.json", actions), ("characters.json", characters),
                            ("provenance.json", provenance)):
            write_json(stage / name, value)
        (stage / "npm-export.json").write_bytes(raw)
        # Validate the manifest beside its existing visual index.
        import tempfile

        from gil_replay.catalog_fetch import _write_json_atomic
        with tempfile.NamedTemporaryFile(dir=root, suffix=".json", delete=False) as stream:
            candidate = Path(stream.name)
        try:
            _write_json_atomic(candidate, manifest)
            CardCatalog.load(candidate)
        finally:
            candidate.unlink(missing_ok=True)
        write_json(stage / "snapshot.catalog.json", manifest)
        for name in ("npm-export.json", "action_cards.json", "characters.json",
                     "provenance.json", "snapshot.catalog.json"):
            atomic_write_bytes(root / name, (stage / name).read_bytes())
    print(f"Built {len(actions)} cards and {len(characters)} characters from {exported['version']}")


if __name__ == "__main__":
    main()
