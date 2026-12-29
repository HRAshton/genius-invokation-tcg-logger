import unittest

from tools.check_assets import is_asset, validate


class AssetInventoryTests(unittest.TestCase):
    def test_prototype_inventory_and_release_approval_are_distinct(self):
        entry = {"path": "tests/fixtures/image.png", "git_blob_sha1": "a" * 40,
                 "provenance": "Source not established", "redistribution": "unreviewed",
                 "rights_evidence": None, "privacy_review": "unreviewed"}
        inventory = {"schema_version": 1, "assets": [entry]}
        tracked = {entry["path"]: entry["git_blob_sha1"]}
        self.assertEqual(validate(inventory, tracked), [])
        self.assertTrue(validate(inventory, tracked, require_approved=True))
        entry.update(redistribution="approved", privacy_review="approved",
                     rights_evidence="Example approval reference")
        self.assertEqual(validate(inventory, tracked, require_approved=True), [])

    def test_missing_and_changed_assets_fail_even_in_prototype(self):
        entry = {"path": "asset.png", "git_blob_sha1": "a" * 40,
                 "provenance": "Unknown", "redistribution": "approved",
                 "rights_evidence": None, "privacy_review": "approved"}
        errors = validate({"schema_version": 1, "assets": [entry]},
                          {"asset.png": "b" * 40, "new.png": "c" * 40})
        self.assertTrue(any("changed" in error for error in errors))
        self.assertTrue(any("Missing asset" in error for error in errors))
        self.assertTrue(any("rights evidence" in error for error in errors))

    def test_embedded_and_external_asset_paths(self):
        self.assertTrue(is_asset("src/gil_replay/phone_enemy.py"))
        self.assertTrue(is_asset("tests/fixtures/metadata.json"))
        self.assertTrue(is_asset("unexpected/image.png"))
        self.assertFalse(is_asset("src/gil_replay/state.py"))
