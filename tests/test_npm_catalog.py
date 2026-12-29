import json
import os
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gil_replay import npm_catalog


class NpmCatalogTests(unittest.TestCase):
    def setUp(self):
        npm_catalog.check_npm_version.cache_clear()
        self.addCleanup(npm_catalog.check_npm_version.cache_clear)
        self.environment = patch.dict(os.environ, {"GIL_CATALOG_OFFLINE": "0", "GIL_CATALOG_NPM_CHECK": "1"})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_semver_precedence(self):
        key = npm_catalog._version_key
        self.assertEqual(key("0.17.4+gi-5-8-0"), key("0.17.4"))
        self.assertLess(key("1.0.0-rc.2"), key("1.0.0-rc.10"))
        self.assertLess(key("1.0.0-rc.10"), key("1.0.0"))
        with self.assertRaises(ValueError):
            key("unknown")

    def test_warns_once_for_update_and_keeps_working_offline(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "catalog.json"
            path.write_text(json.dumps({"source": {"npm_package": {
                "name": npm_catalog.PACKAGE, "version": "0.17.4"
            }}}), encoding="utf-8")
            with patch.object(npm_catalog, "published_version", return_value="0.18.0") as fetch:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    npm_catalog.check_npm_version(path)
                    npm_catalog.check_npm_version(path)
                self.assertEqual(fetch.call_count, 1)
                self.assertEqual(len(caught), 1)
                self.assertIn("0.18.0", str(caught[0].message))
            npm_catalog.check_npm_version.cache_clear()
            with (patch.object(npm_catalog, "published_version", side_effect=OSError("offline")),
                  self.assertWarnsRegex(UserWarning, "локальный снимок")):
                npm_catalog.check_npm_version(path)

    def test_offline_skips_registry(self):
        with (patch.dict(os.environ, {"GIL_CATALOG_OFFLINE": "1"}),
              patch.object(npm_catalog, "published_version") as fetch):
            npm_catalog.check_npm_version(Path("unused"))
            fetch.assert_not_called()
