from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .canonical import sha256_value

DEFAULT_CATALOG_CACHE_DIR = Path(
    os.environ.get("GIL_CATALOG_CACHE_DIR", Path.home() / ".gil-logger" / "catalogs")
).resolve()


class CatalogError(ValueError):
    pass


CARD_TYPES = frozenset({"character", "event", "equipment", "support"})
PLAYABLE_CARD_TYPES = frozenset({"event", "equipment", "support"})
_SUBTYPE_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _normalize_label(value: Any) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", str(value).strip().lower()).strip("_")


def _normalize_subtypes(raw_card: dict[str, Any]) -> list[str]:
    candidates: list[Any] = []
    for field in ("card_subtypes", "subtypes", "tags", "labels"):
        value = raw_card.get(field)
        if isinstance(value, list):
            candidates.extend(value)
        elif isinstance(value, str):
            candidates.append(value)
    extra_json = raw_card.get("extra_json")
    if isinstance(extra_json, dict):
        for field in ("card_subtypes", "subtypes", "tags", "labels"):
            value = extra_json.get(field)
            if isinstance(value, list):
                candidates.extend(value)
            elif isinstance(value, str):
                candidates.append(value)
    normalized: list[str] = []
    for candidate in candidates:
        subtype = _normalize_label(candidate)
        if subtype and _SUBTYPE_PATTERN.fullmatch(subtype) and subtype not in normalized:
            normalized.append(subtype)
    return normalized


def _parse_cost_mapping(raw_cost: dict[str, Any]) -> dict[str, int]:
    parsed_cost: dict[str, int] = {}
    for key, amount in raw_cost.items():
        normalized_key = _normalize_label(key)
        if not normalized_key:
            continue
        try:
            parsed_amount = int(amount)
        except (TypeError, ValueError):
            continue
        if parsed_amount < 0:
            raise CatalogError("Negative card cost is not allowed")
        parsed_cost[normalized_key] = parsed_cost.get(normalized_key, 0) + parsed_amount
    return parsed_cost


def _parse_cost_string(raw_cost: str) -> dict[str, int]:
    parsed_cost: dict[str, int] = {}
    for fragment in re.split(r"\s*\+\s*", raw_cost):
        fragment = fragment.strip()
        if not fragment:
            continue
        match = re.match(r"(?P<amount>\d+)\s*(?P<label>[A-Za-z][A-Za-z0-9 _-]*)$", fragment)
        if not match:
            continue
        normalized_key = _normalize_label(match.group("label"))
        if not normalized_key:
            continue
        amount = int(match.group("amount"))
        if amount < 0:
            raise CatalogError("Negative card cost is not allowed")
        parsed_cost[normalized_key] = parsed_cost.get(normalized_key, 0) + amount
    return parsed_cost


def _parse_cost_value(raw_cost: Any) -> dict[str, int]:
    if isinstance(raw_cost, dict):
        return _parse_cost_mapping(raw_cost)
    if isinstance(raw_cost, str):
        return _parse_cost_string(raw_cost)
    return {}


def _version_key(value: str | None) -> tuple[int, ...]:
    if value is None:
        return (0,)
    tokens = [int(part) for part in re.findall(r"\d+", str(value))]
    return tuple(tokens) if tokens else (0,)


def _is_usable_default_catalog(path: Path) -> bool:
    try:
        catalog = CardCatalog.load(path)
    except CatalogError:
        return False
    if not catalog.cards:
        return False
    visual_index = catalog.manifest.get("visual_index")
    # A non-empty user-supplied cache remains usable for metadata-only work.
    # Automatically synchronized catalogs always include the external index.
    if not isinstance(visual_index, dict):
        return True
    index_path = catalog.visual_index_path
    return index_path is not None and index_path.is_file()


def _is_fresh_default_catalog(path: Path) -> bool:
    try:
        max_age_hours = float(os.environ.get("GIL_CATALOG_MAX_AGE_HOURS", "24"))
        age_seconds = max(0.0, time.time() - path.stat().st_mtime)
    except (OSError, ValueError):
        return False
    return max_age_hours > 0 and age_seconds <= max_age_hours * 3600


def resolve_default_catalog(
    *,
    cache_dir: Path | str | None = None,
    preferred_version: str | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> CardCatalog:
    if cache_dir is None and preferred_version is None:
        from .local_catalog import snapshot_manifest

        # Both GIL and host adapters use the same checkout snapshot by default.
        local = snapshot_manifest()
        if os.environ.get("GIL_LOCAL_CATALOG_DIR") or local.is_file():
            from .npm_catalog import check_npm_version

            check_npm_version(local.resolve())
            return CardCatalog.load(local)
        npm_project = Path(__file__).resolve().parents[2] / "npm" / "package.json"
        if npm_project.is_file():
            raise CatalogError(
                "Local npm catalog is missing. Run npm ci --prefix GIL/npm, then "
                "python GIL/tools/bootstrap_npm_snapshot.py --package "
                "GIL/npm/node_modules/@gi-tcg/static-data --out GIL/catalog/local-snapshot"
            )
    target_dir = Path(cache_dir or DEFAULT_CATALOG_CACHE_DIR).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    def choose_catalog_path() -> Path | None:
        candidates = sorted(target_dir.glob("*.catalog.json"), key=lambda path: path.name.lower())
        if not candidates:
            return None
        if preferred_version:
            exact = target_dir / f"{preferred_version}.catalog.json"
            if exact.exists():
                return exact
            version_matches = [
                path
                for path in candidates
                if _version_key(path.stem) == _version_key(preferred_version)
            ]
            if version_matches:
                return max(version_matches, key=lambda path: _version_key(path.stem))
        latest_named = target_dir / "latest.catalog.json"
        if latest_named.exists():
            return latest_named
        manifest_candidates = []
        for path in candidates:
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(manifest, dict):
                manifest_candidates.append((path, str(manifest.get("game_version", path.stem))))
        if manifest_candidates:
            return max(
                manifest_candidates,
                key=lambda item: _version_key(item[1]),
            )[0]
        return max(candidates, key=lambda path: _version_key(path.stem))

    offline = os.environ.get("GIL_CATALOG_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
    chosen = choose_catalog_path()
    if chosen is not None and _is_usable_default_catalog(chosen):
        if offline or _is_fresh_default_catalog(chosen):
            return CardCatalog.load(chosen)
        from .catalog_fetch import CatalogFetchError, synchronize_current_catalog

        try:
            synchronize_current_catalog(chosen, progress=progress)
            return CardCatalog.load(chosen)
        except CatalogFetchError:
            if os.environ.get("GIL_CATALOG_REQUIRE_FRESH", "").strip().lower() in {
                "1",
                "true",
                "yes",
            }:
                raise
            return CardCatalog.load(chosen)

    if offline:
        raise CatalogError(
            "The current card catalog is missing and GIL_CATALOG_OFFLINE forbids automatic download"
        )
    from .catalog_fetch import synchronize_current_catalog

    destination = target_dir / "latest.catalog.json"
    synchronize_current_catalog(destination, reuse_existing=True, progress=progress)
    return CardCatalog.load(destination)


def refresh_default_catalog(
    *,
    cache_dir: Path | str | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> CardCatalog:
    """Rebuild the current external catalog and replace the cached revision atomically."""
    from .catalog_fetch import synchronize_current_catalog

    target_dir = Path(cache_dir or DEFAULT_CATALOG_CACHE_DIR).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    destination = target_dir / "latest.catalog.json"
    synchronize_current_catalog(destination, progress=progress)
    return CardCatalog.load(destination)


def build_catalog_manifest_from_upstream(
    items: list[dict[str, Any]],
    *,
    catalog_id: str,
    game_version: str,
    revision: str,
    source: dict[str, Any],
) -> dict[str, Any]:
    cards: list[dict[str, Any]] = []
    for raw_card in items:
        if not isinstance(raw_card, dict):
            raise CatalogError("Upstream catalog items must be objects")
        if raw_card.get("id") is None:
            raise CatalogError("Upstream catalog items require an id")
        raw_type = raw_card.get("card_type", raw_card.get("kind", raw_card.get("type")))
        if raw_type is None:
            raise CatalogError(f"Missing card type for upstream card {raw_card['id']}")
        card_type = str(raw_type).strip().lower()
        if card_type not in CARD_TYPES:
            raise CatalogError(
                f"Unsupported card_type for upstream card {raw_card['id']}: {card_type}"
            )
        name = raw_card.get("name")
        if not str(name).strip():
            raise CatalogError(f"Missing card name for upstream card {raw_card['id']}")
        names = {"en": str(name)}
        raw_names = raw_card.get("names")
        if isinstance(raw_names, dict):
            for locale, value in raw_names.items():
                if str(value).strip():
                    names[str(locale)] = str(value)
        card = {
            "id": str(raw_card["id"]),
            "card_type": card_type,
            "card_subtypes": _normalize_subtypes(raw_card),
            "names": names,
            "cost": _parse_cost_value(raw_card.get("cost")),
            "image": str(raw_card["image_url"]) if raw_card.get("image_url") else None,
            "image_sha256": (
                str(raw_card["image_sha256"]) if raw_card.get("image_sha256") else None
            ),
        }
        for field in (
            "category",
            "description",
            "element",
            "external_id",
            "extra_json",
            "is_retired",
            "owned",
            "text_search",
        ):
            if field in raw_card and raw_card[field] is not None:
                card[field] = raw_card[field]
        cards.append(card)
    return {
        "schema_version": 2,
        "catalog_id": str(catalog_id),
        "game_version": str(game_version),
        "revision": str(revision),
        "source": dict(source),
        "cards": cards,
        "characters": [],
        "skills": [],
    }


def build_catalog_from_genshin_db(
    action_cards: list[dict[str, Any]],
    character_cards: list[dict[str, Any]],
    *,
    revision: str,
    game_version: str = "current",
    image_assets: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Normalize the current English genshin-db TCG snapshot.

    ``image_assets`` is the merged content of genshin-db's
    ``src/data/image/tcgactioncards.json`` and
    ``src/data/image/tcgcharactercards.json``. The adapter stores asset keys;
    a separate data-pack step may resolve those keys to licensed image files
    and add hashes without changing logger code.
    """
    assets = image_assets or {}
    type_map = {
        "event card": "event",
        "equipment card": "equipment",
        "support card": "support",
    }
    cards: list[dict[str, Any]] = []
    for raw in action_cards:
        card_type = type_map.get(str(raw.get("cardtypetext", "")).strip().lower())
        if card_type is None:
            raise CatalogError(f"Unsupported genshin-db card type for {raw.get('id')}")
        slug = _normalize_label(raw.get("name", "")).replace("_", "")
        asset = assets.get(slug, {})
        cards.append(
            {
                "id": str(raw["id"]),
                "card_type": card_type,
                "card_subtypes": [
                    label for value in raw.get("tagstext", []) if (label := _normalize_label(value))
                ],
                "names": {"en": str(raw["name"])},
                "cost": _genshin_db_cost(raw.get("playcost", [])),
                "description_en": str(raw.get("description", "")),
                "image_asset": asset.get("filename_cardface_HD") or asset.get("filename_cardface"),
                "upstream_slug": slug,
            }
        )

    characters: list[dict[str, Any]] = []
    skills: list[dict[str, Any]] = []
    for raw in character_cards:
        slug = _normalize_label(raw.get("name", "")).replace("_", "")
        asset = assets.get(slug, {})
        skill_ids: list[str] = []
        for raw_skill in raw.get("skills", []):
            skill_id = str(raw_skill["id"])
            skill_ids.append(skill_id)
            skills.append(
                {
                    "id": skill_id,
                    "character_id": str(raw["id"]),
                    "names": {"en": str(raw_skill["name"])},
                    "skill_type": str(raw_skill.get("type", "unknown")),
                    "description_en": str(raw_skill.get("description", "")),
                    "cost": _genshin_db_cost(raw_skill.get("playcost", [])),
                }
            )
        characters.append(
            {
                "id": str(raw["id"]),
                "names": {"en": str(raw["name"])},
                "hp": int(raw.get("hp", 10)),
                "max_energy": int(raw.get("maxenergy", 0)),
                "tags": [_normalize_label(value) for value in raw.get("tagstext", [])],
                "skill_ids": skill_ids,
                "image_asset": asset.get("filename_cardface_HD") or asset.get("filename_icon"),
                "upstream_slug": slug,
            }
        )
    return {
        "$schema": "./catalog.schema.json",
        "format": "gil-entity-catalog",
        "schema_version": 2,
        "catalog_id": "genshin-db-current-en",
        "game_version": str(game_version),
        "revision": str(revision),
        "source": {
            "name": "theBowja/genshin-db",
            "url": "https://github.com/theBowja/genshin-db",
            "license": "MIT",
            "data_locale": "English",
        },
        "cards": cards,
        "characters": characters,
        "skills": skills,
    }


def _genshin_db_cost(raw_cost: Any) -> dict[str, int]:
    if not isinstance(raw_cost, list):
        return {}
    result: dict[str, int] = {}
    for item in raw_cost:
        if not isinstance(item, dict):
            continue
        label = str(item.get("costtype", "")).removeprefix("GCG_COST_")
        key = _normalize_label(label)
        if key:
            result[key] = result.get(key, 0) + int(item.get("count", 0))
    return result


@dataclass(frozen=True)
class CardRecord:
    id: str
    card_type: str
    subtypes: tuple[str, ...]
    names: dict[str, str]
    cost: dict[str, int]
    image: str | None
    image_sha256: str | None
    raw: dict[str, Any]

    @property
    def kind(self) -> str:
        """Compatibility alias for catalog schema 1 adapters."""
        return self.card_type


class CardCatalog:
    """Versioned, source-agnostic card data loaded separately from logger code."""

    def __init__(self, manifest: dict[str, Any], source_path: Path):
        self.manifest = manifest
        self.source_path = source_path
        self.catalog_id = str(manifest.get("catalog_id", "default-local"))
        self.game_version = str(manifest.get("game_version", "latest"))
        self.revision = str(manifest.get("revision", "latest"))
        self.schema_version = int(manifest.get("schema_version", 2))
        self.cards: dict[str, CardRecord] = {}
        self.characters = self._load_named_entities(manifest.get("characters", []), "character")
        self.skills = self._load_named_entities(manifest.get("skills", []), "skill")
        for raw_card in manifest["cards"]:
            if not isinstance(raw_card, dict):
                raise CatalogError("Every catalog card must be an object")
            card_id = str(raw_card["id"])
            if not card_id:
                raise CatalogError("Card id cannot be empty")
            if card_id in self.cards:
                raise CatalogError(f"Duplicate card id: {card_id}")
            if self.schema_version >= 2 and "card_type" not in raw_card:
                raise CatalogError(f"Catalog schema 2 requires card_type for card {card_id}")
            raw_type = raw_card.get("card_type", raw_card.get("kind"))
            if raw_type is None:
                raise CatalogError(f"Missing card_type for card {card_id}")
            card_type = str(raw_type).strip().lower()
            if card_type not in CARD_TYPES:
                raise CatalogError(f"Unsupported card_type for card {card_id}: {card_type}")
            raw_subtypes = raw_card.get("card_subtypes", raw_card.get("subtypes", []))
            if not isinstance(raw_subtypes, list):
                raise CatalogError(f"card_subtypes must be an array for card {card_id}")
            subtypes = tuple(dict.fromkeys(str(value).strip().lower() for value in raw_subtypes))
            if any(not _SUBTYPE_PATTERN.fullmatch(value) for value in subtypes):
                raise CatalogError(f"Invalid card subtype for card {card_id}")
            names = {str(locale): str(name) for locale, name in raw_card.get("names", {}).items()}
            if self.schema_version >= 2 and not names.get("en", "").strip():
                raise CatalogError(f"Catalog card {card_id} requires an English name")
            cost = {str(kind): int(amount) for kind, amount in raw_card.get("cost", {}).items()}
            if any(amount < 0 for amount in cost.values()):
                raise CatalogError(f"Negative cost for card {card_id}")
            self.cards[card_id] = CardRecord(
                id=card_id,
                card_type=card_type,
                subtypes=subtypes,
                names=names,
                cost=cost,
                image=str(raw_card["image"]) if raw_card.get("image") else None,
                image_sha256=(
                    str(raw_card["image_sha256"]) if raw_card.get("image_sha256") else None
                ),
                raw=dict(raw_card),
            )

    @staticmethod
    def _load_named_entities(raw_entities: Any, kind: str) -> dict[str, dict[str, Any]]:
        if not isinstance(raw_entities, list):
            raise CatalogError(f"Catalog {kind}s must be an array")
        result: dict[str, dict[str, Any]] = {}
        for raw in raw_entities:
            if not isinstance(raw, dict) or raw.get("id") is None:
                raise CatalogError(f"Every catalog {kind} requires an id")
            entity_id = str(raw["id"])
            names = raw.get("names", {})
            if not isinstance(names, dict) or not str(names.get("en", "")).strip():
                raise CatalogError(f"Catalog {kind} {entity_id} requires an English name")
            if entity_id in result:
                raise CatalogError(f"Duplicate {kind} id: {entity_id}")
            result[entity_id] = dict(raw)
        return result

    @classmethod
    def load(cls, path: Path) -> CardCatalog:
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise CatalogError(f"Cannot read catalog {path}: {error}") from error
        if not isinstance(manifest, dict):
            raise CatalogError("Catalog root must be an object")
        required = {"schema_version", "catalog_id", "revision", "source", "cards"}
        missing = sorted(required - manifest.keys())
        if missing:
            raise CatalogError("Missing catalog fields: " + ", ".join(missing))
        if int(manifest["schema_version"]) not in {1, 2}:
            raise CatalogError(f"Unsupported catalog schema: {manifest['schema_version']}")
        if not isinstance(manifest["source"], dict):
            raise CatalogError("Catalog source must be an object")
        if not isinstance(manifest["cards"], list):
            raise CatalogError("Catalog cards must be an array")
        return cls(manifest, path.resolve())

    def get(self, card_id: str | int) -> CardRecord:
        resolved = str(card_id)
        try:
            return self.cards[resolved]
        except KeyError as error:
            raise CatalogError(f"Unknown card id: {resolved}") from error

    @property
    def visual_index_path(self) -> Path | None:
        visual_index = self.manifest.get("visual_index")
        if not isinstance(visual_index, dict) or not visual_index.get("path"):
            return None
        raw_path = str(visual_index["path"])
        portable = PurePosixPath(raw_path.replace("\\", "/"))
        if portable.is_absolute() or ".." in portable.parts or not portable.parts:
            raise CatalogError("Catalog visual index path escapes the catalog directory")
        candidate = (self.source_path.parent / Path(*portable.parts)).resolve()
        if not candidate.is_relative_to(self.source_path.parent.resolve()):
            raise CatalogError("Catalog visual index path escapes the catalog directory")
        return candidate

    def played_card_payload(self, card_id: str | int, *, count: int = 1) -> dict[str, Any]:
        """Build a canonical card-play payload from catalog data, never from OCR text."""
        card = self.get(card_id)
        if card.card_type not in PLAYABLE_CARD_TYPES:
            raise CatalogError(f"Card {card.id} cannot be played from hand: {card.card_type}")
        if int(count) < 1:
            raise CatalogError("Played card count must be positive")
        normalized_record = {
            "card_id": card.id,
            "card_type": card.card_type,
            "card_subtypes": list(card.subtypes),
            "name_en": card.names["en"],
            "cost": card.cost,
            "image_sha256": card.image_sha256,
        }
        return {
            "card_id": card.id,
            "name_en": card.names["en"],
            "card_type": card.card_type,
            "card_subtypes": list(card.subtypes),
            "count": int(count),
            "catalog_ref": {
                "catalog_id": self.catalog_id,
                "game_version": self.game_version,
                "revision": self.revision,
                "record_sha256": sha256_value(normalized_record),
            },
        }

    def summary(self) -> dict[str, Any]:
        types: dict[str, int] = {}
        subtypes: dict[str, int] = {}
        for card in self.cards.values():
            types[card.card_type] = types.get(card.card_type, 0) + 1
            for subtype in card.subtypes:
                subtypes[subtype] = subtypes.get(subtype, 0) + 1
        return {
            "valid": True,
            "catalog_id": self.catalog_id,
            "game_version": self.game_version,
            "revision": self.revision,
            "cards": len(self.cards),
            "characters": len(self.characters),
            "skills": len(self.skills),
            "types": dict(sorted(types.items())),
            "subtypes": dict(sorted(subtypes.items())),
            "source": self.manifest["source"],
            "visual_index": self.manifest.get("visual_index"),
        }


def validate_card_play_payload(payload: dict[str, Any]) -> None:
    required = {"card_id", "name_en", "card_type", "card_subtypes", "catalog_ref"}
    missing = sorted(required - payload.keys())
    if missing:
        raise CatalogError("Missing card_played fields: " + ", ".join(missing))
    if not isinstance(payload["card_id"], str) or not payload["card_id"].strip():
        raise CatalogError("card_id must be a nonempty string")
    if not isinstance(payload["name_en"], str) or not payload["name_en"].strip():
        raise CatalogError("name_en must be a nonempty string")
    card_type = str(payload["card_type"])
    if card_type not in PLAYABLE_CARD_TYPES:
        raise CatalogError(f"Invalid played card_type: {card_type}")
    subtypes = payload["card_subtypes"]
    if not isinstance(subtypes, list) or any(
        not _SUBTYPE_PATTERN.fullmatch(str(value)) for value in subtypes
    ):
        raise CatalogError("Invalid card_subtypes in card_played")
    if len(set(str(value) for value in subtypes)) != len(subtypes):
        raise CatalogError("Duplicate card_subtypes in card_played")
    if int(payload.get("count", 1)) < 1:
        raise CatalogError("Played card count must be positive")
    catalog_ref = payload["catalog_ref"]
    if not isinstance(catalog_ref, dict):
        raise CatalogError("catalog_ref must be an object")
    ref_required = {"catalog_id", "game_version", "revision", "record_sha256"}
    if ref_required - catalog_ref.keys():
        raise CatalogError("Incomplete catalog_ref in card_played")
    if not _SHA256_PATTERN.fullmatch(str(catalog_ref["record_sha256"])):
        raise CatalogError("Invalid catalog record hash in card_played")
