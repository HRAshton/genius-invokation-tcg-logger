import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from catalog_fixtures import require_snapshot_files

from gil_replay.catalog import CatalogError, resolve_default_catalog
from gil_replay.local_catalog import (
    action_rows,
    bgr_templates,
    character_rows,
    load_snapshot,
    provenance,
    rgb_templates,
    snapshot_manifest,
)
from gil_replay.visual_identity import CatalogVisualMatcher


class LocalCatalogTests(unittest.TestCase):
    def test_default_and_visual_index(self):
        require_snapshot_files(self, "snapshot.catalog.json", "action_cards.json",
                               "characters.json", "provenance.json", "card_faces.npz")
        with patch.dict(os.environ, {"GIL_LOCAL_CATALOG_DIR": str(snapshot_manifest().parent)}):
            catalog = resolve_default_catalog()
        self.assertEqual(catalog.catalog_id, "local-gi-tcg-snapshot")
        self.assertEqual(catalog.game_version, "unknown")
        self.assertEqual(len(catalog.cards), len(action_rows()))
        self.assertEqual(len(catalog.characters), len(character_rows()))
        self.assertTrue(provenance()["catalog"]["package_version_verified"])
        image = rgb_templates("cards")[action_rows()[312701]["art"]]
        ranked = CatalogVisualMatcher(catalog).rank(image, entity_kind="card", limit=3)
        self.assertEqual(ranked[0].entity_id, "312701")
        self.assertTrue(catalog.visual_index_path.is_file())

    def test_isolated_gil_import(self):
        source = Path(__file__).resolve().parents[1] / "src"
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from gil_replay.local_catalog import load_snapshot; "
            "c=load_snapshot(); print(c.catalog_id, len(c.cards))"
        )
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_synthetic_manifest(root)
            env = dict(os.environ, GIL_LOCAL_CATALOG_DIR=str(root), GIL_CATALOG_OFFLINE="1")
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-c", code, str(source)],
                env=env, capture_output=True, text=True, check=True,
            )
        self.assertEqual(result.stdout.strip(), "synthetic 1")

    @staticmethod
    def write_synthetic_manifest(root):
        manifest = {
            "schema_version": 2,
            "catalog_id": "synthetic",
            "game_version": "unknown",
            "revision": "fixture",
            "source": {"name": "synthetic test data"},
            "cards": [{"id": 1, "card_type": "event", "names": {"en": "Test card"}}],
        }
        (root / "snapshot.catalog.json").write_text(json.dumps(manifest), encoding="utf-8")

    def test_synthetic_snapshot_resolves_without_network(self):
        with TemporaryDirectory() as temporary:
            self.write_synthetic_manifest(Path(temporary))
            with (
                patch.dict(os.environ, {
                    "GIL_LOCAL_CATALOG_DIR": temporary, "GIL_CATALOG_OFFLINE": "1",
                }),
                patch("gil_replay.npm_catalog.published_version") as npm,
                patch("gil_replay.catalog_fetch.synchronize_current_catalog") as refresh,
            ):
                self.assertEqual(load_snapshot().catalog_id, "synthetic")
                self.assertEqual(resolve_default_catalog().get(1).names["en"], "Test card")
                npm.assert_not_called()
                refresh.assert_not_called()

    def test_caches_follow_selected_snapshot_and_replaced_files(self):
        def write_snapshot(root, entity_id, pixel):
            for filename in ("action_cards.json", "characters.json"):
                path = root / filename
                path.write_text(json.dumps([{"id": entity_id}]), encoding="utf-8")
            image = np.full((2, 2, 3), pixel, dtype=np.uint8)
            np.savez(root / "character_faces.npz", portrait=image)

        with TemporaryDirectory() as temporary:
            first = Path(temporary) / "first"
            second = Path(temporary) / "second"
            first.mkdir()
            second.mkdir()
            write_snapshot(first, 1, 10)
            write_snapshot(second, 2, 20)
            for root, entity_id, pixel in ((first, 1, 10), (second, 2, 20), (first, 1, 10)):
                with self.subTest(root=root), patch.dict(os.environ, {"GIL_LOCAL_CATALOG_DIR": str(root)}):
                    self.assertEqual(set(action_rows()), {entity_id})
                    self.assertEqual(set(character_rows()), {entity_id})
                    self.assertTrue(np.all(bgr_templates("characters")["portrait"] == pixel))
                    self.assertTrue(np.all(rgb_templates("characters")["portrait"] == pixel))
            replacement = Path(temporary) / "replacement"
            replacement.mkdir()
            write_snapshot(replacement, 123, 30)
            for path in replacement.iterdir():
                path.replace(first / path.name)
            with patch.dict(os.environ, {"GIL_LOCAL_CATALOG_DIR": str(first)}):
                self.assertEqual(set(action_rows()), {123})
                self.assertEqual(set(character_rows()), {123})
                self.assertTrue(np.all(rgb_templates("characters")["portrait"] == 30))

    def test_explicit_missing_snapshot_fails(self):
        with (
            TemporaryDirectory() as temporary,
            patch.dict(os.environ, {"GIL_LOCAL_CATALOG_DIR": temporary}),
            self.assertRaises(CatalogError),
        ):
            resolve_default_catalog()
