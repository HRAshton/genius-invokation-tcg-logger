"""Check tracked asset inventory and optionally require documented release approval."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "ASSET_PROVENANCE.json"
PREFIXES = ("src/gil_replay/assets/", "tests/fixtures/")
EMBEDDED = {"src/gil_replay/phone_enemy.py"}
MEDIA_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".npz", ".mp4", ".mkv", ".gif", ".wav", ".ogg", ".ttf", ".otf"}


def is_asset(path: str) -> bool:
    return (path.startswith(PREFIXES) or path in EMBEDDED
            or Path(path).suffix.lower() in MEDIA_SUFFIXES)


def tracked_assets(root: Path) -> dict[str, str]:
    result = subprocess.run(["git", "ls-files", "--stage", "-z"], cwd=root,
                            capture_output=True, check=True)
    assets = {}
    for record in result.stdout.decode("utf-8").split("\0"):
        if not record:
            continue
        metadata, path = record.split("\t", 1)
        _, digest, stage = metadata.split()
        if is_asset(path):
            if stage != "0":
                raise ValueError(f"Unmerged asset: {path}")
            assets[path] = digest
    return assets


def validate(inventory: dict[str, Any], tracked: dict[str, str],
             *, require_approved: bool = False) -> list[str]:
    if inventory.get("schema_version") != 1 or not isinstance(inventory.get("assets"), list):
        raise ValueError("Invalid asset inventory")
    errors: list[str] = []
    listed: set[str] = set()
    for item in inventory["assets"]:
        path = item["path"]
        if path in listed:
            errors.append(f"Duplicate inventory entry: {path}")
        listed.add(path)
        if tracked.get(path) != item["git_blob_sha1"]:
            errors.append(f"Untracked or changed asset: {path}")
        if item.get("redistribution") not in {"unreviewed", "approved", "denied"}:
            errors.append(f"Invalid redistribution status: {path}")
        if item.get("privacy_review") not in {"unreviewed", "approved", "denied"}:
            errors.append(f"Invalid privacy status: {path}")
        if not isinstance(item.get("provenance"), str) or not item["provenance"].strip():
            errors.append(f"Missing provenance: {path}")
        if item.get("redistribution") == "approved" and not item.get("rights_evidence"):
            errors.append(f"Missing rights evidence: {path}")
        if require_approved and (item.get("redistribution") != "approved"
                                 or item.get("privacy_review") != "approved"):
            errors.append(f"Release review outstanding: {path}")
    errors.extend(f"Missing asset inventory entry: {path}" for path in sorted(tracked.keys() - listed))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-approved", action="store_true",
                        help="Require documented rights and privacy approval for publication")
    args = parser.parse_args()
    inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))
    tracked = tracked_assets(ROOT)
    errors = validate(inventory, tracked, require_approved=args.require_approved)
    if args.require_approved:
        # The index alone cannot establish the identity of modified local files.
        changed = subprocess.run(["git", "diff", "--quiet", "HEAD", "--",
                                  "ASSET_PROVENANCE.json", *sorted(tracked)], cwd=ROOT)
        if changed.returncode != 0:
            errors.append("Commit and review local asset/inventory changes before publication")
    for error in errors:
        print(error)
    if not errors:
        print(f"Inventory matches {len(tracked)} tracked asset entries.")
        if not args.require_approved:
            pending = sum(item["redistribution"] != "approved" or item["privacy_review"] != "approved"
                          for item in inventory["assets"])
            print(f"{pending} entries require rights or privacy review before publication.")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
