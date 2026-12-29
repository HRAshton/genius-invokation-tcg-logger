from __future__ import annotations

import hashlib
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image

from .catalog import CardCatalog, CatalogError


def difference_hash(image: Image.Image | np.ndarray) -> str:
    """Return the standard 64-bit dHash of an image."""
    source = Image.fromarray(image) if isinstance(image, np.ndarray) else image
    gray = source.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    values = np.asarray(gray, dtype=np.uint8)
    bits = values[:, 1:] > values[:, :-1]
    return f"{int.from_bytes(np.packbits(bits).tobytes(), 'big'):016x}"


def hamming_distance(left: str, right: str) -> int:
    if len(left) != 16 or len(right) != 16:
        raise ValueError("Visual hashes must be 16 hexadecimal characters")
    return (int(left, 16) ^ int(right, 16)).bit_count()


@dataclass(frozen=True)
class VisualMatch:
    entity_id: str
    entity_kind: str
    name_en: str
    distance: int
    confidence: float
    catalog_revision: str


@dataclass(frozen=True)
class VisualCandidate:
    entity_id: str
    entity_kind: str
    name_en: str
    distance: int
    confidence: float


class CatalogVisualMatcher:
    """Language-independent matcher backed by catalog artwork hashes."""

    def __init__(self, catalog: CardCatalog):
        self.catalog = catalog
        self._entries: list[tuple[str, str, str, str]] = []
        self._rank_cache_limit = 4096
        self._rank_cache: OrderedDict[tuple[str, str, int, str], list[VisualCandidate]] = (
            OrderedDict()
        )
        self._template_ids = np.asarray([], dtype=str)
        self._template_kinds = np.asarray([], dtype=str)
        self._template_names = np.asarray([], dtype=str)
        self._template_kind_indices: dict[str, np.ndarray] = {}
        self._templates: dict[str, np.ndarray] = {}
        self._template_rgb_f32: dict[str, np.ndarray] = {}
        self._template_gray_f32: dict[str, np.ndarray] = {}
        self._template_centered_norms: dict[str, np.ndarray] = {}
        for card in catalog.cards.values():
            self._add("card", card.id, card.names, card.raw)
        for entity_id, raw in catalog.characters.items():
            self._add("character", entity_id, raw["names"], raw)
        for entity_id, raw in catalog.skills.items():
            self._add("skill", entity_id, raw["names"], raw)
        self._load_template_index()

    @property
    def has_visual_index(self) -> bool:
        return bool(self._entries or self._templates)

    def _load_template_index(self) -> None:
        path = self.catalog.visual_index_path
        if path is None:
            return
        if not path.is_file():
            raise CatalogError(f"Catalog visual index is missing: {path}")
        metadata = self.catalog.manifest["visual_index"]
        try:
            # Hash and decode the same bytes, avoiding a check-then-reopen race.
            raw = path.read_bytes()
            expected = metadata.get("sha256")
            if expected is not None:
                if not isinstance(expected, str) or hashlib.sha256(raw).hexdigest() != expected.lower():
                    raise CatalogError("Catalog visual index SHA-256 mismatch")
            else:
                warnings.warn(
                    "Catalog visual index has no pinned SHA-256; rebuild the snapshot",
                    RuntimeWarning, stacklevel=2,
                )
            with np.load(BytesIO(raw), allow_pickle=False) as index:
                ids, kinds, names = (index[key] for key in ("ids", "kinds", "names"))
                templates = {profile: index[profile] for profile in ("full", "inner", "top")}
        except CatalogError:
            raise
        except (OSError, KeyError, ValueError) as error:
            raise CatalogError(f"Cannot load catalog visual index {path}: {error}") from error
        if any(values.ndim != 1 or values.dtype.kind not in {"U", "S"}
               for values in (ids, kinds, names)):
            raise CatalogError("Catalog visual index requires one-dimensional text entity arrays")
        ids, kinds, names = (values.astype(str) for values in (ids, kinds, names))
        count = len(ids)
        if not count or len(kinds) != count or len(names) != count:
            raise CatalogError("Catalog visual index has inconsistent entity arrays")
        declared_count = metadata.get("indexed_entities")
        if declared_count is not None and declared_count != count:
            raise CatalogError("Catalog visual index entity count mismatch")
        shapes = {"full": (72, 42, 3), "inner": (56, 32, 3), "top": (24, 56, 3)}
        for profile, values in templates.items():
            if values.dtype != np.uint8 or values.shape != (count, *shapes[profile]):
                raise CatalogError(f"Catalog visual index has invalid {profile} shape or dtype")
        entities = {
            "card": {card.id: card.names.get("en") for card in self.catalog.cards.values()},
            "character": {key: value["names"]["en"] for key, value in self.catalog.characters.items()},
            "skill": {key: value["names"]["en"] for key, value in self.catalog.skills.items()},
        }
        seen = set()
        for entity_id, kind, name in zip(ids, kinds, names, strict=True):
            key = (kind, entity_id)
            if key in seen or entities.get(kind, {}).get(entity_id) != name:
                raise CatalogError(f"Catalog visual index has duplicate or inconsistent entity: {key}")
            seen.add(key)
        self._template_ids = ids
        self._template_kinds = kinds
        self._template_names = names
        self._template_kind_indices = {
            kind: np.flatnonzero(kinds == kind) for kind in np.unique(kinds)
        }
        self._templates = templates
        self._template_rgb_f32 = {
            profile: values.astype(np.float32) for profile, values in templates.items()
        }
        self._template_gray_f32 = {
            profile: np.asarray(np.mean(values, axis=3, dtype=np.float32))
            for profile, values in self._template_rgb_f32.items()
        }
        self._template_centered_norms = {
            profile: self._centered_reference_norms(values)
            for profile, values in self._template_rgb_f32.items()
        }
        full_rgb = self._template_rgb_f32["full"]
        upper_height = max(1, round(full_rgb.shape[1] * 0.80))
        self._template_centered_norms["upper"] = self._centered_reference_norms(
            full_rgb[:, :upper_height]
        )

    def _add(
        self,
        kind: str,
        entity_id: str,
        names: dict[str, Any],
        raw: dict[str, Any],
    ) -> None:
        visual_hashes = raw.get("visual_hashes")
        if isinstance(visual_hashes, dict):
            for profile, visual_hash in visual_hashes.items():
                if visual_hash:
                    self._entries.append(
                        (str(visual_hash), f"{kind}:{profile}", entity_id, str(names["en"]))
                    )
            return
        visual_hash = raw.get("visual_hash")
        if visual_hash:
            self._entries.append((str(visual_hash), f"{kind}:full", entity_id, str(names["en"])))

    def match(
        self,
        image: Image.Image | np.ndarray,
        *,
        entity_kind: str | None = None,
        visual_profile: str = "full",
        max_distance: int = 24,
        minimum_margin: int = 2,
    ) -> VisualMatch | None:
        candidates = self.rank(
            image,
            entity_kind=entity_kind,
            visual_profile=visual_profile,
        )
        if not candidates:
            return None
        best = candidates[0]
        second_distance = candidates[1].distance if len(candidates) > 1 else 64
        if best.distance > max_distance or second_distance - best.distance < minimum_margin:
            return None
        return VisualMatch(
            entity_id=best.entity_id,
            entity_kind=best.entity_kind,
            name_en=best.name_en,
            distance=best.distance,
            confidence=best.confidence,
            catalog_revision=self.catalog.revision,
        )

    def rank(
        self,
        image: Image.Image | np.ndarray,
        *,
        entity_kind: str | None = None,
        visual_profile: str = "full",
        limit: int = 3,
    ) -> list[VisualCandidate]:
        """Return nearest catalog entries without asserting an identity."""
        if visual_profile not in {"full", "inner", "top", "upper", "artwork"}:
            raise ValueError(f"Unsupported visual profile: {visual_profile}")
        query_key = (
            entity_kind or "*",
            visual_profile,
            int(limit),
            difference_hash(image),
        )
        cached = self._rank_cache.get(query_key)
        if cached is not None:
            self._rank_cache.move_to_end(query_key)
            return list(cached)
        if self._templates and (visual_profile in self._templates or visual_profile == "upper"):
            ranked = self._rank_templates(
                image,
                entity_kind=entity_kind,
                visual_profile=visual_profile,
                limit=limit,
            )
        else:
            query = query_key[3]
            raw_ranked = sorted(
                (
                    hamming_distance(query, visual_hash),
                    stored_kind.split(":", 1)[0],
                    entity_id,
                    name,
                )
                for visual_hash, stored_kind, entity_id, name in self._entries
                if (entity_kind is None or stored_kind.split(":", 1)[0] == entity_kind)
                and stored_kind.partition(":")[2] == visual_profile
            )
            ranked = self._deduplicate_candidates(
                [
                    VisualCandidate(
                        entity_id=entity_id,
                        entity_kind=kind,
                        name_en=name,
                        distance=distance,
                        confidence=round(1.0 - distance / 64.0, 6),
                    )
                    for distance, kind, entity_id, name in raw_ranked
                ],
                limit=limit,
            )
        self._rank_cache[query_key] = list(ranked)
        self._rank_cache.move_to_end(query_key)
        if len(self._rank_cache) > self._rank_cache_limit:
            self._rank_cache.popitem(last=False)
        return list(ranked)

    @staticmethod
    def _resize_rgb(image: Image.Image | np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        source = Image.fromarray(image) if isinstance(image, np.ndarray) else image
        height, width = shape[0], shape[1]
        return np.asarray(
            source.convert("RGB").resize((width, height), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )

    @staticmethod
    def _inner_crop(image: Image.Image | np.ndarray) -> Image.Image:
        source = Image.fromarray(image) if isinstance(image, np.ndarray) else image
        width, height = source.size
        return source.crop(
            (
                round(0.08 * width),
                round(0.08 * height),
                round(0.92 * width),
                round(0.92 * height),
            )
        )

    @staticmethod
    def _color_similarity(references: np.ndarray, query: np.ndarray) -> np.ndarray:
        delta = np.abs(references - query[None, :, :, :])
        return 1.0 - np.mean(delta, axis=(1, 2, 3)) / 255.0

    @staticmethod
    def _gray_similarity(references: np.ndarray, query: np.ndarray) -> np.ndarray:
        return 1.0 - np.mean(np.abs(references - query[None, :, :]), axis=(1, 2)) / 255.0

    @staticmethod
    def _normalized_similarity(references: np.ndarray, query: np.ndarray) -> np.ndarray:
        """Compare structure after removing global brightness and color bias.

        Captured card faces are composited by the game, dimmed by selection
        overlays, and affected by video tone mapping. Absolute RGB distance can
        therefore rank a similarly colored but unrelated card above the same
        artwork. Normalized correlation preserves the artwork layout while
        remaining insensitive to those global shifts.
        """
        norms = CatalogVisualMatcher._centered_reference_norms(references)
        return CatalogVisualMatcher._normalized_similarity_precomputed(
            references,
            norms,
            query,
        )

    @staticmethod
    def _centered_reference_norms(references: np.ndarray) -> np.ndarray:
        flattened = references.reshape(len(references), -1)
        means = np.mean(flattened, axis=1)
        squared_norms = np.sum(flattened * flattened, axis=1)
        squared_norms -= flattened.shape[1] * means * means
        return np.sqrt(np.maximum(squared_norms, 0.0)).astype(np.float32)

    @staticmethod
    def _normalized_similarity_precomputed(
        references: np.ndarray,
        reference_norms: np.ndarray,
        query: np.ndarray,
    ) -> np.ndarray:
        flattened = references.reshape(len(references), -1)
        flattened_query = query.reshape(-1)
        centered_query = flattened_query - np.mean(flattened_query)
        query_norm = float(np.sqrt(np.sum(centered_query * centered_query)))
        denominator = reference_norms * query_norm
        # The centered query sums to zero, so subtracting each reference mean
        # before the dot product would not change the numerator. Keeping the
        # template matrix as a view avoids a large per-query allocation.
        correlation = np.divide(
            flattened @ centered_query,
            denominator,
            out=np.zeros(len(references), dtype=np.float32),
            where=denominator > 1e-6,
        )
        return np.clip((correlation + 1.0) / 2.0, 0.0, 1.0)

    def _template_similarity(
        self,
        references_rgb: np.ndarray,
        references_gray: np.ndarray,
        reference_norms: np.ndarray,
        query_rgb: np.ndarray,
        query_gray: np.ndarray,
    ) -> np.ndarray:
        scores = 0.50 * self._color_similarity(references_rgb, query_rgb)
        scores += 0.15 * self._gray_similarity(references_gray, query_gray)
        scores += 0.35 * self._normalized_similarity_precomputed(
            references_rgb,
            reference_norms,
            query_rgb,
        )
        return scores

    def _rank_templates(
        self,
        image: Image.Image | np.ndarray,
        *,
        entity_kind: str | None,
        visual_profile: str,
        limit: int,
    ) -> list[VisualCandidate]:
        if limit <= 0:
            return []
        if visual_profile == "upper":
            full_rgb = self._template_rgb_f32["full"]
            upper_height = max(1, round(full_rgb.shape[1] * 0.80))
            references_rgb = full_rgb[:, :upper_height]
            references_gray = np.asarray(np.mean(references_rgb, axis=3, dtype=np.float32))
            reference_norms = self._template_centered_norms["upper"]
        else:
            references_rgb = self._template_rgb_f32[visual_profile]
            references_gray = self._template_gray_f32[visual_profile]
            reference_norms = self._template_centered_norms[visual_profile]
        ids = self._template_ids
        kinds = self._template_kinds
        names = self._template_names
        if entity_kind is not None:
            indices = self._template_kind_indices.get(entity_kind)
            if indices is None or len(indices) == 0:
                return []
            references_rgb = references_rgb[indices]
            references_gray = references_gray[indices]
            reference_norms = reference_norms[indices]
            ids = ids[indices]
            kinds = kinds[indices]
            names = names[indices]
        # A caller selecting the ``top`` profile supplies the visible top
        # portion of a fanned card. Cropping it again would discard most of
        # the only available artwork.
        query_rgb = self._resize_rgb(image, references_rgb.shape[1:]).astype(np.float32)
        query_gray = np.asarray(np.mean(query_rgb, axis=2, dtype=np.float32))
        scores = self._template_similarity(
            references_rgb,
            references_gray,
            reference_norms,
            query_rgb,
            query_gray,
        )
        if visual_profile == "full":
            inner_references_rgb = self._template_rgb_f32["inner"]
            inner_references_gray = self._template_gray_f32["inner"]
            inner_reference_norms = self._template_centered_norms["inner"]
            if entity_kind is not None:
                inner_references_rgb = inner_references_rgb[indices]
                inner_references_gray = inner_references_gray[indices]
                inner_reference_norms = inner_reference_norms[indices]
            inner_query_rgb = self._resize_rgb(
                self._inner_crop(image), inner_references_rgb.shape[1:]
            ).astype(np.float32)
            inner_query_gray = np.asarray(np.mean(inner_query_rgb, axis=2, dtype=np.float32))
            inner_scores = self._template_similarity(
                inner_references_rgb,
                inner_references_gray,
                inner_reference_norms,
                inner_query_rgb,
                inner_query_gray,
            )
            scores = 0.4 * scores + 0.6 * inner_scores

        candidate_pool = min(len(scores), max(limit * 8, 32))
        if candidate_pool >= len(scores):
            order = np.argsort(scores)[::-1]
        else:
            pool = np.argpartition(-scores, candidate_pool - 1)[:candidate_pool]
            order = pool[np.argsort(scores[pool])[::-1]]
        candidates: list[VisualCandidate] = []
        for index in order:
            kind = str(kinds[index])
            score = float(np.clip(scores[index], 0.0, 1.0))
            candidates.append(
                VisualCandidate(
                    entity_id=str(ids[index]),
                    entity_kind=kind,
                    name_en=str(names[index]),
                    distance=round((1.0 - score) * 64),
                    confidence=round(score, 6),
                )
            )
        return self._deduplicate_candidates(candidates, limit=limit)

    @staticmethod
    def _deduplicate_candidates(
        candidates: list[VisualCandidate], *, limit: int
    ) -> list[VisualCandidate]:
        result: list[VisualCandidate] = []
        seen: set[tuple[str, str]] = set()
        for candidate in candidates:
            key = (candidate.entity_kind, candidate.name_en)
            if key in seen:
                continue
            seen.add(key)
            result.append(candidate)
            if len(result) >= max(0, int(limit)):
                break
        return result
