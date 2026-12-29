"""Build GIL's normalized manifest and visual index from the local snapshot."""
import hashlib
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gil_replay import catalog_fetch as fetch
from gil_replay.catalog_adapter import _cost
from gil_replay.local_catalog import (
    action_rows,
    bgr_templates,
    character_rows,
    provenance,
    snapshot_directory,
)


def features(bgr):
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Cannot encode reference image")
    return fetch._artwork_features(encoded.tobytes())


def main():
    root = snapshot_directory()
    source_files = ("action_cards.json", "characters.json", "card_faces.npz",
                    "character_faces.npz", "character_icons.npz", "provenance.json")
    digest = hashlib.sha256()
    for name in source_files:
        digest.update(name.encode() + b"\0" + hashlib.sha256((root / name).read_bytes()).digest())
    revision = digest.hexdigest()
    actions, characters = action_rows(), character_rows()
    card_images = bgr_templates("cards")
    character_images = bgr_templates("characters")
    type_map = {"GCG_CARD_EVENT": "event", "GCG_CARD_MODIFY": "equipment",
                "GCG_CARD_ASSIST": "support"}
    cards, chars, entities = [], [], []
    for row in actions.values():
        kind = type_map.get(row["type"])
        if kind is None:
            continue
        cost = _cost(row.get("cost"))
        card = dict(id=str(row["id"]), card_type=kind, card_subtypes=[],
                    names={"en": row["name"]}, cost=cost,
                    description_raw=row.get("description", ""), image_asset=row.get("art"))
        image = card_images.get(row.get("art"))
        if image is not None:
            feature = features(image)
            card.update(image_sha256=feature.sha256, visual_hash=feature.visual_hashes["full"],
                        visual_hashes=feature.visual_hashes)
            entities.append(("card", card["id"], row["name"], feature))
        cards.append(card)
    for row in characters.values():
        character = dict(id=str(row["id"]), names={"en": row["name"]}, hp=row.get("hp"),
                         max_energy=row.get("energy"), tags=row.get("tags", []),
                         skills=row.get("skills", []), image_asset=row.get("art"))
        image = character_images.get(str(row["id"]))
        if image is not None:
            feature = features(image)
            character.update(image_sha256=feature.sha256, visual_hash=feature.visual_hashes["full"],
                             visual_hashes=feature.visual_hashes)
            entities.append(("character", character["id"], row["name"], feature))
        chars.append(character)
    manifest = dict(format="gil-entity-catalog", schema_version=2,
                    catalog_id="local-gi-tcg-snapshot", game_version="unknown",
                    revision=revision, source=provenance()["catalog"],
                    cards=cards, characters=chars, skills=[],
                    visual_index=dict(format="numpy-npz", version=1, path="snapshot.templates.npz",
                                      profiles=["full", "inner", "top"],
                                      indexed_entities=len(entities),
                                      source_images_retained=True))
    fetch._write_templates_atomic(root / "snapshot.templates.npz", entities)
    manifest["visual_index"]["sha256"] = hashlib.sha256(
        (root / "snapshot.templates.npz").read_bytes()
    ).hexdigest()
    fetch._write_json_atomic(root / "snapshot.catalog.json", manifest)
    print(f"Built {len(cards)} cards, {len(chars)} characters, {len(entities)} visual references")


if __name__ == "__main__":
    main()
