import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from gil_replay.catalog import CatalogError, resolve_default_catalog
from gil_replay.local_catalog import (
    action_rows, character_rows, load_snapshot, provenance, rgb_templates, snapshot_manifest,
)
from gil_replay.visual_identity import CatalogVisualMatcher


@unittest.skipUnless(snapshot_manifest().is_file(), "local source snapshot not installed")
class LocalCatalogTests(unittest.TestCase):
    def test_default_and_visual_index(self):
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
        result = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(source)],
                                capture_output=True, text=True, check=True)
        self.assertIn("local-gi-tcg-snapshot 449", result.stdout)

    def test_explicit_missing_snapshot_fails(self):
        with patch.dict(os.environ, {"GIL_LOCAL_CATALOG_DIR": str(snapshot_manifest().parent / "missing")}):
            with self.assertRaises(CatalogError):
                resolve_default_catalog()
