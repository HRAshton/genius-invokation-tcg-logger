import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from catalog_fixtures import require_snapshot_files

from gil_replay.catalog import CatalogError, resolve_default_catalog
from gil_replay.local_catalog import (
    action_rows, character_rows, load_snapshot, provenance, rgb_templates, snapshot_manifest,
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

    def test_explicit_missing_snapshot_fails(self):
        with TemporaryDirectory() as temporary:
            with patch.dict(os.environ, {"GIL_LOCAL_CATALOG_DIR": temporary}):
                with self.assertRaises(CatalogError):
                    resolve_default_catalog()
