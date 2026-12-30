import unittest
from unittest.mock import patch

import numpy as np

from gil_replay import phone_objects as objects


class SupportMatchingBoundsTests(unittest.TestCase):
    def test_block_bound_never_exceeds_full_pixel_distance(self):
        rng = np.random.default_rng(17)
        refs = rng.integers(0, 256, (8, 2, 47, 37, 3), dtype=np.int16)
        tile = rng.integers(0, 256, (47, 37, 3), dtype=np.uint8)
        lower = np.abs(objects._block_sums(refs) - objects._block_sums(tile)).sum(axis=(2, 3, 4))
        full = np.abs(refs - tile).sum(axis=(2, 3, 4))
        self.assertTrue(np.all(lower <= full))

    def test_pruned_match_agrees_with_full_comparison(self):
        rng = np.random.default_rng(9)
        refs = rng.integers(0, 256, (10, 2, 47, 37, 3), dtype=np.int16)
        ids = list(range(10))
        try:
            with patch.object(objects, "_catalog_support_references", return_value=(refs, ids)):
                objects._support_block_sums.cache_clear()
                self.assertEqual(objects._support_identity(refs[3, 1].astype(np.uint8)), 3)
                self.assertIsNone(objects._support_identity(np.zeros((47, 37, 3), dtype=np.uint8)))
        finally:
            objects._support_block_sums.cache_clear()
