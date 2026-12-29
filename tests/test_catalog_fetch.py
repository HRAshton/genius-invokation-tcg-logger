import json
import multiprocessing
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from gil_replay.catalog import CardCatalog, CatalogError
from gil_replay.catalog_fetch import (
    CATALOG_LOCALE,
    _artwork_features,
    _catalog_lock,
    CatalogFetchError,
    build_catalog_from_static_payloads,
    synchronize_current_catalog,
)
from gil_replay.visual_identity import CatalogVisualMatcher


def _image_bytes(color: tuple[int, int, int], accent: tuple[int, int, int]) -> bytes:
    image = Image.new("RGB", (70, 120), color)
    for x in range(14, 56):
        for y in range(18, 78):
            if (x // 7 + y // 9) % 2:
                image.putpixel((x, y), accent)
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def _hold_catalog_lock(destination, ready, release):
    with _catalog_lock(destination):
        ready.set()
        release.wait(60)


class CatalogFetchTests(unittest.TestCase):
    def test_documented_static_api_locale_and_malformed_records_are_dropped(self) -> None:
        self.assertEqual(CATALOG_LOCALE, "CHS")
        manifest = build_catalog_from_static_payloads(
            [],
            [
                {
                    "id": 1,
                    "name": "Only localized name",
                    "cardFace": "localized",
                    "type": "GCG_CARD_EVENT",
                },
                {
                    "id": 2,
                    "englishName": "Valid card",
                    "cardFace": "valid",
                    "type": "GCG_CARD_EVENT",
                },
            ],
            revision="test",
            endpoint="https://example.invalid/api",
        )
        self.assertEqual([item["id"] for item in manifest["cards"]], ["2"])
        self.assertEqual(manifest["source"]["records_dropped"]["action_cards"], 1)

    def test_kernel_lock_contention_and_abandoned_owner_recovery(self) -> None:
        # Spawn works on Windows and Linux and uses actual OS locks.
        context = multiprocessing.get_context("spawn")
        with TemporaryDirectory() as temporary:
            destination = Path(temporary) / "latest.catalog.json"
            ready = context.Event()
            release = context.Event()
            owner = context.Process(target=_hold_catalog_lock, args=(destination, ready, release))
            owner.start()
            try:
                self.assertTrue(ready.wait(30), "Child did not acquire catalog lock")
                with patch("gil_replay.catalog_fetch.LOCK_WAIT_SECONDS", 0.2):
                    with self.assertRaisesRegex(CatalogFetchError, "Timed out"):
                        with _catalog_lock(destination):
                            self.fail("Two catalog writers acquired the same lock")
                self.assertTrue(owner.is_alive(), "Lock acquisition killed the active writer")
                owner.terminate()
                owner.join(10)
                self.assertFalse(owner.is_alive())
                with patch("gil_replay.catalog_fetch.LOCK_WAIT_SECONDS", 1):
                    with _catalog_lock(destination):
                        pass
                self.assertTrue(destination.with_suffix(".json.lock.v2").exists())
            finally:
                release.set()
                if owner.is_alive():
                    owner.terminate()
                owner.join(10)
                owner.close()

    def test_failed_feature_build_releases_catalog_lock(self) -> None:
        characters = []
        actions = [
            {
                "id": 1,
                "englishName": "Valid card",
                "cardFace": "valid",
                "type": "GCG_CARD_EVENT",
            }
        ]

        def request_json(url: str):
            payload = characters if url.endswith("/characters") else actions
            return payload, json.dumps({"success": True, "data": payload}).encode()

        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            destination = Path(temporary) / "latest.catalog.json"
            destination.write_text("last-valid-cache", encoding="utf-8")
            with self.assertRaisesRegex(CatalogError, "feature failed"):
                synchronize_current_catalog(
                    destination,
                    endpoint="https://example.invalid/api",
                    request_json=request_json,
                    feature_loader=lambda _asset: (_ for _ in ()).throw(
                        CatalogError("feature failed")
                    ),
                )
            with patch("gil_replay.catalog_fetch.LOCK_WAIT_SECONDS", 0.2):
                with _catalog_lock(destination):
                    pass
            self.assertEqual(destination.read_text(encoding="utf-8"), "last-valid-cache")

    def test_shared_skill_ids_are_merged_across_character_variants(self) -> None:
        characters = []
        for character_id, name in ((1, "Variant A"), (2, "Variant B")):
            characters.append(
                {
                    "id": character_id,
                    "englishName": name,
                    "cardFace": f"character-{character_id}",
                    "skills": [{"id": 99, "englishName": "Shared Skill", "type": "normal"}],
                }
            )
        manifest = build_catalog_from_static_payloads(
            characters,
            [],
            revision="test",
            endpoint="https://example.invalid/api",
        )
        self.assertEqual(len(manifest["skills"]), 1)
        self.assertEqual(manifest["skills"][0]["character_ids"], ["1", "2"])

    def test_sync_writes_english_catalog_and_external_template_index(self) -> None:
        characters = [
            {
                "id": 1604,
                "englishName": "Albedo",
                "cardFace": "Character_Albedo",
                "hp": 12,
                "maxEnergy": 2,
                "tags": ["GCG_TAG_ELEMENT_GEO", "GCG_TAG_WEAPON_SWORD"],
                "skills": [
                    {
                        "id": 16042,
                        "englishName": "Abiogenesis: Solar Isotoma",
                        "type": "GCG_SKILL_TAG_E",
                        "playCost": [{"type": "GCG_COST_DICE_GEO", "count": 3}],
                    }
                ],
                "sinceVersion": "v3.3.0",
            }
        ]
        actions = [
            {
                "id": 332004,
                "englishName": "Strategize",
                "cardFace": "Action_Strategize",
                "type": "GCG_CARD_EVENT",
                "tags": [],
                "playCost": [{"type": "GCG_COST_DICE_VOID", "count": 1}],
                "sinceVersion": "v3.3.0",
            }
        ]
        raw_by_asset = {
            "Character_Albedo": _image_bytes((40, 65, 120), (230, 210, 80)),
            "Action_Strategize": _image_bytes((120, 35, 90), (245, 180, 215)),
        }

        def request_json(url: str):
            payload = characters if url.endswith("/characters") else actions
            raw = json.dumps({"success": True, "data": payload}).encode()
            return payload, raw

        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            catalog_path = Path(temporary) / "latest.catalog.json"
            progress_events: list[tuple[str, int, int]] = []
            synchronize_current_catalog(
                catalog_path,
                endpoint="https://example.invalid/api",
                request_json=request_json,
                feature_loader=lambda asset: _artwork_features(raw_by_asset[asset]),
                progress=lambda stage, completed, total: progress_events.append(
                    (stage, completed, total)
                ),
            )
            catalog = CardCatalog.load(catalog_path)
            index_path = catalog.visual_index_path
            self.assertIsNotNone(index_path)
            assert index_path is not None
            self.assertTrue(index_path.is_file())
            with np.load(index_path, allow_pickle=False) as index:
                self.assertEqual(index["full"].shape[0], 2)
                self.assertEqual(set(index["kinds"].astype(str)), {"card", "character"})

            matcher = CatalogVisualMatcher(catalog)
            with Image.open(BytesIO(raw_by_asset["Action_Strategize"])) as query:
                match = matcher.match(query.convert("RGB"), entity_kind="card")

        self.assertEqual(catalog.get("332004").names["en"], "Strategize")
        self.assertEqual(catalog.characters["1604"]["names"]["en"], "Albedo")
        self.assertEqual(catalog.skills["16042"]["names"]["en"], "Abiogenesis: Solar Isotoma")
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.entity_id, "332004")
        self.assertEqual(match.name_en, "Strategize")
        self.assertIn(("metadata", 2, 2), progress_events)
        self.assertIn(("artwork", 2, 2), progress_events)
        self.assertIn(("complete", 2, 2), progress_events)


if __name__ == "__main__":
    unittest.main()
