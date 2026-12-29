import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gil_replay.catalog import (
    CardCatalog,
    CatalogError,
    build_catalog_from_genshin_db,
    build_catalog_manifest_from_upstream,
    resolve_default_catalog,
)
from gil_replay.catalog_fetch import CatalogFetchError


class CatalogTests(unittest.TestCase):
    def test_current_genshin_db_adapter_keeps_english_characters_and_skills(self) -> None:
        manifest = build_catalog_from_genshin_db(
            [
                {
                    "id": 332054,
                    "name": "A Blessing From M",
                    "cardtypetext": "Event Card",
                    "tagstext": ["Simulanka"],
                    "playcost": [],
                }
            ],
            [
                {
                    "id": 1604,
                    "name": "Albedo",
                    "hp": 12,
                    "maxenergy": 2,
                    "tagstext": ["Geo", "Sword", "Mondstadt"],
                    "skills": [
                        {
                            "id": 16042,
                            "name": "Abiogenesis: Solar Isotoma",
                            "type": "Elemental Skill",
                            "playcost": [{"costtype": "GCG_COST_DICE_GEO", "count": 3}],
                        }
                    ],
                }
            ],
            revision="8b15995",
        )
        self.assertEqual(manifest["cards"][0]["names"]["en"], "A Blessing From M")
        self.assertEqual(manifest["characters"][0]["names"]["en"], "Albedo")
        self.assertEqual(
            manifest["skills"][0]["names"]["en"],
            "Abiogenesis: Solar Isotoma",
        )
        self.assertEqual(manifest["skills"][0]["cost"], {"dice_geo": 3})

    def test_example_catalog_is_valid(self) -> None:
        path = Path(__file__).parents[1] / "catalog" / "example.catalog.json"
        summary = CardCatalog.load(path).summary()
        self.assertTrue(summary["valid"])
        self.assertEqual(summary["cards"], 0)

    def test_duplicate_stable_ids_are_rejected(self) -> None:
        value = {
            "schema_version": 1,
            "catalog_id": "test",
            "game_version": "1",
            "revision": "abc",
            "source": {},
            "cards": [
                {"id": 42, "kind": "event"},
                {"id": 42, "kind": "event"},
            ],
        }
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            path = Path(temporary) / "catalog.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaises(CatalogError):
                CardCatalog.load(path)

    def test_played_card_type_and_subtypes_are_catalog_derived(self) -> None:
        value = {
            "schema_version": 2,
            "catalog_id": "test-catalog",
            "game_version": "6.2",
            "revision": "abc123",
            "source": {},
            "cards": [
                {
                    "id": 332004,
                    "card_type": "event",
                    "card_subtypes": ["food"],
                    "names": {"en": "Example Food"},
                    "cost": {"unaligned": 1},
                }
            ],
        }
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            path = Path(temporary) / "catalog.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            payload = CardCatalog.load(path).played_card_payload(332004)
        self.assertEqual(payload["card_id"], "332004")
        self.assertEqual(payload["card_type"], "event")
        self.assertEqual(payload["card_subtypes"], ["food"])
        self.assertEqual(len(payload["catalog_ref"]["record_sha256"]), 64)

    def test_unknown_primary_type_is_rejected(self) -> None:
        value = {
            "schema_version": 2,
            "catalog_id": "test",
            "game_version": "1",
            "revision": "abc",
            "source": {},
            "cards": [{"id": 1, "card_type": "spell", "card_subtypes": []}],
        }
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            path = Path(temporary) / "catalog.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaises(CatalogError):
                CardCatalog.load(path)

    def test_default_catalog_cache_uses_latest_and_overrides_on_version_change(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            cache_dir = Path(temporary) / "catalog-cache"
            latest_manifest = build_catalog_manifest_from_upstream(
                [{"id": 1, "type": "Support", "name": "Latest card", "cost": "1 Hydro"}],
                catalog_id="default-catalog",
                game_version="latest",
                revision="latest-001",
                source={"name": "default"},
            )
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / "latest.catalog.json").write_text(
                json.dumps(latest_manifest), encoding="utf-8"
            )
            latest_catalog = resolve_default_catalog(cache_dir=cache_dir)
            self.assertEqual(latest_catalog.game_version, "latest")

            override_manifest = build_catalog_manifest_from_upstream(
                [{"id": 2, "type": "Equipment", "name": "Override card", "cost": "2 Geo"}],
                catalog_id="default-catalog",
                game_version="6.3",
                revision="6.3-009",
                source={"name": "default"},
            )
            (cache_dir / "6.3.catalog.json").write_text(
                json.dumps(override_manifest), encoding="utf-8"
            )
            override_catalog = resolve_default_catalog(cache_dir=cache_dir, preferred_version="6.3")
            self.assertEqual(override_catalog.game_version, "6.3")
            self.assertEqual(override_catalog.get(2).names["en"], "Override card")

    def test_stale_cache_survives_failed_refresh(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            cache_dir = Path(temporary)
            manifest = build_catalog_manifest_from_upstream(
                [{"id": 1, "type": "Support", "name": "Cached card", "cost": "1 Hydro"}],
                catalog_id="cached-catalog",
                game_version="7.0",
                revision="cached-revision",
                source={"name": "injected"},
            )
            destination = cache_dir / "latest.catalog.json"
            destination.write_text(json.dumps(manifest), encoding="utf-8")
            os.utime(destination, (1, 1))
            with (
                patch.dict(os.environ, {"GIL_CATALOG_MAX_AGE_HOURS": "1"}),
                patch(
                    "gil_replay.catalog_fetch.synchronize_current_catalog",
                    side_effect=CatalogFetchError("offline"),
                ),
            ):
                catalog = resolve_default_catalog(cache_dir=cache_dir)
            self.assertEqual(catalog.revision, "cached-revision")
            self.assertEqual(json.loads(destination.read_text())["revision"], "cached-revision")

    def test_offline_stale_cache_never_refreshes(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            cache_dir = Path(temporary)
            manifest = build_catalog_manifest_from_upstream(
                [{"id": 1, "type": "Support", "name": "Cached card", "cost": "1 Hydro"}],
                catalog_id="cached-catalog",
                game_version="7.0",
                revision="cached-revision",
                source={"name": "injected"},
            )
            destination = cache_dir / "latest.catalog.json"
            destination.write_text(json.dumps(manifest), encoding="utf-8")
            os.utime(destination, (1, 1))
            with (
                patch.dict(os.environ, {
                    "GIL_CATALOG_OFFLINE": "1",
                    "GIL_CATALOG_MAX_AGE_HOURS": "1",
                }),
                patch("gil_replay.catalog_fetch.synchronize_current_catalog") as synchronize,
            ):
                catalog = resolve_default_catalog(cache_dir=cache_dir)
                synchronize.assert_not_called()
            self.assertEqual(catalog.revision, "cached-revision")

    def test_offline_without_cache_has_actionable_failure(self) -> None:
        with (
            TemporaryDirectory(dir=Path(__file__).parent) as temporary,
            patch.dict(os.environ, {"GIL_CATALOG_OFFLINE": "1"}),
            self.assertRaisesRegex(CatalogError, "missing.*OFFLINE.*download"),
        ):
            resolve_default_catalog(cache_dir=Path(temporary))

    def test_upstream_card_json_is_normalized_into_catalog_manifest(self) -> None:
        upstream_items = [
            {
                "id": 332004,
                "type": "Event",
                "name": "Example Food",
                "cost": "1 Unaligned + 2 Hydro",
                "image_url": "https://example.invalid/card.png",
                "extra_json": {"tags": ["Food"]},
            }
        ]
        manifest = build_catalog_manifest_from_upstream(
            upstream_items,
            catalog_id="gi-data-6.2",
            game_version="6.2",
            revision="abc123",
            source={
                "name": "theBowja/genshin-db",
                "url": "https://github.com/theBowja/genshin-db",
            },
        )
        self.assertEqual(manifest["schema_version"], 2)
        self.assertEqual(manifest["cards"][0]["card_type"], "event")
        self.assertEqual(manifest["cards"][0]["card_subtypes"], ["food"])
        self.assertEqual(manifest["cards"][0]["cost"], {"unaligned": 1, "hydro": 2})
        self.assertEqual(manifest["source"]["name"], "theBowja/genshin-db")
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            path = Path(temporary) / "catalog.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            catalog = CardCatalog.load(path)
        self.assertEqual(catalog.played_card_payload(332004)["card_type"], "event")

    def test_visual_index_rejects_windows_style_path_traversal(self) -> None:
        value = {
            "schema_version": 2,
            "catalog_id": "test",
            "game_version": "1",
            "revision": "abc",
            "source": {},
            "cards": [],
            "visual_index": {"path": "..\\outside.templates.npz"},
        }
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            path = Path(temporary) / "catalog.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            catalog = CardCatalog.load(path)
            with self.assertRaisesRegex(CatalogError, "escapes"):
                _ = catalog.visual_index_path


if __name__ == "__main__":
    unittest.main()
