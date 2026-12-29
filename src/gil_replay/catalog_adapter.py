"""Pure adapter from Piovium static-data records to the GIL catalog schema."""
from __future__ import annotations

from typing import Any


def _normalized_tag(value: Any) -> str:
    text = str(value).strip().lower()
    if text.startswith("gcg_tag_"):
        text = text[len("gcg_tag_") :]
    return "_".join(part for part in text.replace("-", "_").split("_") if part)


def _cost(raw: Any) -> dict[str, int]:
    result: dict[str, int] = {}
    if not isinstance(raw, list):
        return result
    for item in raw:
        if not isinstance(item, dict):
            continue
        key = str(item.get("type", "")).removeprefix("GCG_COST_").lower()
        if not key:
            continue
        result[key] = result.get(key, 0) + int(item.get("count", 0))
    return result


def _character_element(tags: list[Any]) -> str | None:
    for raw_tag in tags:
        tag = str(raw_tag)
        prefix = "GCG_TAG_ELEMENT_"
        if tag.startswith(prefix):
            return tag.removeprefix(prefix).lower()
    return None


def build_catalog_from_static_payloads(
    characters: list[dict[str, Any]],
    action_cards: list[dict[str, Any]],
    *,
    revision: str,
    endpoint: str,
) -> dict[str, Any]:
    type_map = {
        "GCG_CARD_EVENT": "event",
        "GCG_CARD_MODIFY": "equipment",
        "GCG_CARD_ASSIST": "support",
    }
    cards: list[dict[str, Any]] = []
    dropped_actions = 0
    for raw in action_cards:
        card_type = type_map.get(str(raw.get("type", "")))
        card_id = raw.get("id")
        name = str(raw.get("englishName") or "").strip()
        card_face = str(raw.get("cardFace") or "").strip()
        if card_type is None or card_id is None or not name or not card_face:
            dropped_actions += 1
            continue
        cards.append(
            {
                "id": str(card_id),
                "card_type": card_type,
                "card_subtypes": list(
                    dict.fromkeys(
                        tag for raw_tag in raw.get("tags", []) if (tag := _normalized_tag(raw_tag))
                    )
                ),
                "names": {"en": name},
                "cost": _cost(raw.get("playCost")),
                "description_en": str(raw.get("description") or ""),
                "image_asset": card_face,
                "share_id": raw.get("shareId"),
                "obtainable": bool(raw.get("obtainable", False)),
                "since_version": raw.get("sinceVersion"),
            }
        )

    normalized_characters: list[dict[str, Any]] = []
    skills_by_id: dict[str, dict[str, Any]] = {}
    dropped_characters = 0
    dropped_skills = 0
    for raw in characters:
        character_id = raw.get("id")
        name = str(raw.get("englishName") or "").strip()
        card_face = str(raw.get("cardFace") or "").strip()
        if character_id is None or not name or not card_face:
            dropped_characters += 1
            continue
        character_id_text = str(character_id)
        skill_ids: list[str] = []
        for raw_skill in raw.get("skills", []):
            if not isinstance(raw_skill, dict) or raw_skill.get("id") is None:
                dropped_skills += 1
                continue
            skill_id = str(raw_skill["id"])
            if skill_id not in skill_ids:
                skill_ids.append(skill_id)
            skill = skills_by_id.get(skill_id)
            if skill is None:
                skills_by_id[skill_id] = {
                    "id": skill_id,
                    "character_id": character_id_text,
                    "character_ids": [character_id_text],
                    "names": {"en": str(raw_skill.get("englishName") or skill_id)},
                    "skill_type": str(raw_skill.get("type") or "unknown"),
                    "description_en": str(raw_skill.get("description") or ""),
                    "cost": _cost(raw_skill.get("playCost")),
                }
            elif character_id_text not in skill["character_ids"]:
                skill["character_ids"].append(character_id_text)
        tags = list(raw.get("tags", []))
        normalized_characters.append(
            {
                "id": character_id_text,
                "names": {"en": name},
                "hp": int(raw.get("hp", 10)),
                "max_energy": int(raw.get("maxEnergy", 0)),
                "element": _character_element(tags),
                "tags": [_normalized_tag(value) for value in tags],
                "skill_ids": skill_ids,
                "image_asset": card_face,
                "share_id": raw.get("shareId"),
                "obtainable": bool(raw.get("obtainable", False)),
                "since_version": raw.get("sinceVersion"),
            }
        )

    versions = [
        str(item.get("sinceVersion", ""))
        for item in [*characters, *action_cards]
        if item.get("sinceVersion")
    ]
    latest_introduction = max(versions, key=_version_key, default="").removeprefix("v") or None
    return {
        "format": "gil-entity-catalog",
        "schema_version": 2,
        "catalog_id": "piovium-static-data-current-en",
        "game_version": "unknown",
        "revision": revision,
        "source": {
            "name": "piovium static data API",
            "url": endpoint,
            "data_locale": "English",
            "fetched_automatically": True,
            "latest_introduction_version": latest_introduction,
            "records_dropped": {
                "action_cards": dropped_actions,
                "characters": dropped_characters,
                "skills": dropped_skills,
            },
        },
        "cards": cards,
        "characters": normalized_characters,
        "skills": list(skills_by_id.values()),
    }


def _version_key(value: str) -> tuple[int, ...]:
    digits: list[int] = []
    for part in value.removeprefix("v").split("."):
        try:
            digits.append(int(part))
        except ValueError:
            break
    return tuple(digits) if digits else (0,)


