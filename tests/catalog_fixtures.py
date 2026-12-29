"""Explicit prerequisites for tests using external catalog data."""
import os

from gil_replay.local_catalog import snapshot_directory


def require_snapshot_files(test, *names):
    root = snapshot_directory()
    missing = [name for name in names if not (root / name).is_file()]
    if not missing:
        return
    message = f"Optional catalog integration data missing: {', '.join(missing)} in {root}"
    required = os.environ.get("GIL_REQUIRE_CATALOG_TESTS", "").strip().lower()
    if required in {"1", "true", "yes"}:
        test.fail(message)
    test.skipTest(message)
