import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_catalog_fetch import _image_bytes

from gil_replay.catalog import CardCatalog
from gil_replay.catalog_fetch import _artwork_features, synchronize_current_catalog
from gil_replay.raw_catalog import adapt_raw_catalog


class RawCatalogTests(unittest.TestCase):
    def make_catalog(self, directory: Path) -> Path:
        characters = [{"id": 1, "englishName": "Hero", "cardFace": "hero", "sinceVersion": "v3.0"}]
        actions = [{"id": 2, "englishName": "Card", "cardFace": "card", "type": "GCG_CARD_EVENT"}]

        def request(url):
            records = characters if url.endswith("/characters") else actions
            return records, json.dumps({"success": True, "data": records}).encode()

        features = _artwork_features(_image_bytes((30, 50, 90), (200, 100, 20)))
        destination = directory / "latest.catalog.json"
        synchronize_current_catalog(destination, endpoint="https://example.invalid",
                                    request_json=request, feature_loader=lambda _: features)
        return destination

    def test_offline_roundtrip_and_reuse(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            original = self.make_catalog(root)
            manifest = json.loads(original.read_text(encoding="utf-8"))
            raw = root / manifest["raw_source"]["path"]
            with patch("gil_replay.catalog_fetch.urlopen", side_effect=AssertionError("network")):
                rebuilt = adapt_raw_catalog(raw, root / "rebuilt" / "copy.catalog.json")
                self.assertEqual(CardCatalog.load(rebuilt).summary(), CardCatalog.load(original).summary())
                synchronize_current_catalog(original, reuse_existing=True,
                                          request_json=lambda _: self.fail("unexpected fetch"))
            self.assertEqual(manifest["game_version"], "unknown")
            self.assertEqual(manifest["source"]["latest_introduction_version"], "3.0")

    def test_corruption_does_not_replace_destination(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            original = self.make_catalog(root)
            manifest = json.loads(original.read_text(encoding="utf-8"))
            raw = root / manifest["raw_source"]["path"]
            bundle = json.loads(raw.read_text(encoding="utf-8"))
            bundle["responses"]["characters"]["sha256"] = "bad"
            raw.write_text(json.dumps(bundle), encoding="utf-8")
            before = original.read_bytes()
            with self.assertRaisesRegex(ValueError, "checksum"):
                adapt_raw_catalog(raw, original)
            self.assertEqual(original.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
