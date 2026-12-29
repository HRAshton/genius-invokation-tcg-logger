import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from gil_replay.catalog import CardCatalog
from gil_replay.visual_identity import CatalogVisualMatcher, difference_hash


class VisualIdentityTests(unittest.TestCase):
    def test_normalized_similarity_ignores_uniform_tone_shift(self) -> None:
        reference = np.asarray(
            [
                [[[20, 30, 40], [80, 90, 100]], [[140, 150, 160], [200, 210, 220]]],
                [[[200, 20, 40], [80, 190, 100]], [[40, 150, 210], [20, 10, 120]]],
            ],
            dtype=np.float32,
        )
        query = np.clip(reference[0] * 0.7 + 25.0, 0, 255)
        scores = CatalogVisualMatcher._normalized_similarity(reference, query)
        self.assertGreater(float(scores[0]), 0.99)
        self.assertGreater(float(scores[0]), float(scores[1]))

        norms = CatalogVisualMatcher._centered_reference_norms(reference)
        precomputed = CatalogVisualMatcher._normalized_similarity_precomputed(
            reference,
            norms,
            query,
        )
        np.testing.assert_allclose(precomputed, scores, rtol=1e-6, atol=1e-6)

    def test_match_returns_catalog_english_name_and_stable_id(self) -> None:
        image = Image.new("RGB", (60, 90), "black")
        for x in range(30, 60):
            for y in range(90):
                image.putpixel((x, y), (255, y * 2, 20))
        manifest = {
            "schema_version": 2,
            "catalog_id": "current",
            "game_version": "current",
            "revision": "pinned",
            "source": {},
            "cards": [
                {
                    "id": "42",
                    "card_type": "event",
                    "card_subtypes": [],
                    "names": {"en": "Test Card"},
                    "cost": {},
                    "visual_hash": difference_hash(image),
                }
            ],
            "characters": [],
            "skills": [],
        }
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            path = Path(temporary) / "catalog.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            match = CatalogVisualMatcher(CardCatalog.load(path)).match(image, entity_kind="card")
            ranked = CatalogVisualMatcher(CardCatalog.load(path)).rank(image, entity_kind="card")
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.entity_id, "42")
        self.assertEqual(match.name_en, "Test Card")
        self.assertEqual(ranked[0].entity_id, "42")
        self.assertEqual(ranked[0].distance, 0)


if __name__ == "__main__":
    unittest.main()
