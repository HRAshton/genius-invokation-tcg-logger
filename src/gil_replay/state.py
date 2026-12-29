from __future__ import annotations

from copy import deepcopy
from typing import Any

from .catalog import CatalogError, validate_card_play_payload


class ReplayError(ValueError):
    pass


def _character(character_id: str, max_hp: int = 10, max_energy: int = 3) -> dict[str, Any]:
    return {
        "id": character_id,
        "hp": max_hp,
        "max_hp": max_hp,
        "energy": 0,
        "max_energy": max_energy,
        "defeated": False,
        "auras": [],
        "statuses": {},
    }


def _nullable_count(value: Any) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ReplayError("Expected a nonnegative integer or null")
    return value


def _character_v4(character_id: str, record: dict[str, Any] | None = None) -> dict[str, Any]:
    record = record or {}
    hp = _nullable_count(record.get("hp"))
    return {
        "id": character_id,
        "hp": hp,
        "max_hp": _nullable_count(record.get("max_hp")),
        "energy": _nullable_count(record.get("energy")),
        "max_energy": _nullable_count(record.get("max_energy")),
        "defeated": None if hp is None else hp == 0,
        "auras": None,
        "statuses": {},
    }


def _adjust_count(player: dict[str, Any], key: str, delta: int, *, nullable: bool) -> None:
    value = player[key]
    if nullable and value is None:
        return
    updated = value + delta
    # In an incomplete observational history, a contradiction invalidates
    # the estimate. Never substitute zero for an unknown count.
    player[key] = None if nullable and updated < 0 else updated


def initial_state(
    match_id: str, players: list[dict[str, Any]], *, schema_version: int = 1
) -> dict[str, Any]:
    nullable = schema_version == 4
    state_players: dict[str, Any] = {}
    for player in players:
        player_id = str(player["id"])
        if player_id in state_players:
            raise ReplayError(f"Duplicate player id: {player_id}")
        roster = player.get("characters", [])
        characters = {
            str(item["id"]): (
                _character_v4(str(item["id"]), item) if nullable else _character(
                    str(item["id"]), int(item.get("max_hp", 10)), int(item.get("max_energy", 3))
                )
            )
            for item in roster
        }
        if len(characters) != len(roster):
            raise ReplayError(f"Duplicate character id for {player_id}")
        active = player.get("active_character")
        if active is None and characters and not nullable:
            active = next(iter(characters))
        if active is not None and active not in characters:
            raise ReplayError(f"Unknown initial active character for {player_id}: {active}")
        state_player: dict[str, Any] = {
            "id": player_id,
            "hand_count": _nullable_count(player.get("hand_count")) if nullable else int(player.get("hand_count", 0)),
            "deck_count": _nullable_count(player.get("deck_count")) if nullable else int(player.get("deck_count", 30)),
            "dice": {},
            "dice_total": _nullable_count(player.get("dice_total")) if nullable else 0,
            "active_character": active,
            "characters": characters,
            "combat_statuses": {},
            "summons": {},
            "supports": {},
            "ended_round": None if nullable else False,
        }
        if schema_version >= 3:
            state_player["played_cards"] = []
            state_player["visible_hand"] = []
        state_players[player_id] = state_player
    result: dict[str, Any] = {
        "schema_version": schema_version,
        "match_id": match_id,
        "round": None if nullable else 0,
        "phase": None if nullable else "setup",
        "priority_player": None,
        "winner": None,
        "players": state_players,
    }
    if schema_version >= 2:
        result["battle"] = {"index": None if nullable else 0, "total": None,
                            "active": None if nullable else False}
    validate_state(result)
    return result


def _player(state: dict[str, Any], player_id: str) -> dict[str, Any]:
    try:
        return state["players"][player_id]
    except KeyError as error:
        raise ReplayError(f"Unknown player: {player_id}") from error


def _resolve_character(player: dict[str, Any], character_id: str | None, *,
                       nullable: bool = False) -> dict[str, Any] | None:
    resolved = character_id
    if not resolved or resolved == "active":
        resolved = player.get("active_character")
    if not resolved:
        if nullable:
            return None
        resolved = "unknown_active"
        player["active_character"] = resolved
    if resolved not in player["characters"]:
        player["characters"][resolved] = _character_v4(resolved) if nullable else _character(resolved)
    return player["characters"][resolved]


def _set_collection_item(collection: dict[str, Any], payload: dict[str, Any]) -> None:
    item_id = str(payload["id"])
    if payload.get("removed"):
        collection.pop(item_id, None)
        return
    collection[item_id] = deepcopy(payload.get("value", {}))


def apply_event(state: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    """Apply one canonical event and return a new deterministic state."""
    result = deepcopy(state)
    nullable = state.get("schema_version") == 4
    kind = event["kind"]
    payload = event.get("payload", {})
    actor = event.get("actor")

    if state.get("phase") == "finished":
        raise ReplayError("Event after match end")
    if kind == "match_started":
        return result
    if kind == "battle_started":
        result.setdefault("battle", {})
        result["battle"].update(
            {
                "index": None if nullable and payload.get("inferred") else int(payload["index"]),
                "total": int(payload["total"]) if payload.get("total") is not None else None,
                "active": True,
            }
        )
    elif kind == "battle_counter_observed":
        result.setdefault("battle", {})
        result["battle"].update(
            {
                "index": int(payload["index"]),
                "total": int(payload["total"]),
                "active": True,
            }
        )
    elif kind == "battle_ended":
        result.setdefault("battle", {})
        result["battle"]["active"] = False
    elif kind == "phase_changed":
        result["phase"] = str(payload["phase"])
    elif kind == "round_started":
        if state["round"] is not None and int(payload["round"]) < int(state["round"]):
            raise ReplayError("Round cannot move backwards")
        result["round"] = int(payload["round"])
        result["phase"] = str(payload.get("phase", "roll"))
        for player in result["players"].values():
            player["ended_round"] = None if nullable else False
            if nullable:
                player["dice"] = {}
                player["dice_total"] = None
                if payload.get("unobserved_round_draw"):
                    player["hand_count"] = None
                    player["deck_count"] = None
    elif kind == "turn_started":
        result["priority_player"] = str(payload.get("player_id", actor))
        result["phase"] = str(payload.get("phase", "action"))
    elif kind in {"mulligan_selected", "dice_reroll_selected", "observation_unresolved"}:
        pass
    elif kind == "character_identified":
        player = _player(result, str(actor))
        slot = int(payload["slot"])
        characters = list(player["characters"].values())
        if slot < 0 or slot >= len(characters):
            raise ReplayError(f"Invalid character slot: {slot}")
        characters[slot]["catalog_id"] = str(payload["character_id"])
        characters[slot]["name_en"] = str(payload["name_en"])
    elif nullable and kind == "character_state_observed":
        player = _player(result, str(payload["player_id"]))
        character_id = payload["character_id"]
        if not isinstance(character_id, str) or not character_id or character_id == "active":
            raise ReplayError("Absolute character observation requires a stable character ID")
        character = _resolve_character(player, character_id, nullable=True)
        assert character is not None
        for key in ("hp", "max_hp", "energy", "max_energy"):
            if key in payload:
                character[key] = _nullable_count(payload[key])
        character["defeated"] = None if character["hp"] is None else character["hp"] == 0
    elif nullable and kind == "player_counts_observed":
        player = _player(result, str(actor))
        for key in ("hand_count", "deck_count"):
            if key in payload:
                player[key] = _nullable_count(payload[key])
    elif kind == "character_roster_reset":
        player = _player(result, str(actor))
        if nullable:
            player["characters"] = {
                character_id: _character_v4(character_id) for character_id in player["characters"]
            }
            player["active_character"] = None
        else:
            for character in player["characters"].values():
                character.pop("catalog_id", None)
                character.pop("name_en", None)
    elif kind == "hand_snapshot":
        player = _player(result, str(actor))
        player["visible_hand"] = deepcopy(list(payload.get("cards", [])))
        if payload.get("observed_count") is not None:
            player["hand_count"] = (_nullable_count(payload["observed_count"])
                                    if nullable else int(payload["observed_count"]))
    elif kind == "cards_drawn":
        player = _player(result, str(actor))
        count = int(payload["count"])
        if nullable and count < 0:
            raise ReplayError("Draw count cannot be negative")
        _adjust_count(player, "hand_count", count, nullable=nullable)
        _adjust_count(player, "deck_count", -count, nullable=nullable)
    elif kind == "card_played":
        player = _player(result, str(actor))
        if int(result.get("schema_version", 1)) >= 3:
            try:
                validate_card_play_payload(payload)
            except CatalogError as error:
                raise ReplayError(str(error)) from error
            player["played_cards"].append(
                {
                    "at_ms": int(event["at_ms"]),
                    "card_id": str(payload["card_id"]),
                    "name_en": str(payload.get("name_en", "")),
                    "card_type": str(payload["card_type"]),
                    "card_subtypes": [str(value) for value in payload["card_subtypes"]],
                    "count": int(payload.get("count", 1)),
                }
            )
        count = int(payload.get("count", 1))
        _adjust_count(player, "hand_count", -count, nullable=nullable)
        card_id = str(payload.get("card_id", ""))
        visible_hand = list(player.get("visible_hand", []))
        for index, card in enumerate(visible_hand):
            match = card.get("match", {}) if isinstance(card, dict) else {}
            candidate_ids = (
                {
                    str(candidate.get("entity_id", ""))
                    for candidate in card.get("candidates", [])
                    if isinstance(candidate, dict)
                }
                if isinstance(card, dict)
                else set()
            )
            if str(match.get("entity_id", "")) == card_id or card_id in candidate_ids:
                del visible_hand[index]
                break
        player["visible_hand"] = visible_hand
    elif kind in {"card_discarded", "card_tuned"}:
        player = _player(result, str(actor))
        count = int(payload.get("count", 1))
        if nullable and count < 0:
            raise ReplayError("Removal count cannot be negative")
        if not payload.get("state_already_reconciled", False):
            _adjust_count(player, "hand_count", -count, nullable=nullable)
        card_id = str(payload.get("card_id", ""))
        visible_hand = list(player.get("visible_hand", []))
        if card_id:
            for index, card in enumerate(visible_hand):
                if not isinstance(card, dict):
                    continue
                match = card.get("match", {})
                candidate_ids = {
                    str(candidate.get("entity_id", ""))
                    for candidate in card.get("candidates", [])
                    if isinstance(candidate, dict)
                }
                if str(match.get("entity_id", "")) == card_id or card_id in candidate_ids:
                    del visible_hand[index]
                    break
        player["visible_hand"] = visible_hand
    elif kind == "card_created":
        player = _player(result, str(actor))
        count = int(payload.get("count", 1))
        if nullable and count < 0:
            raise ReplayError("Created card count cannot be negative")
        _adjust_count(player, "hand_count", count, nullable=nullable)
    elif kind in {"dice_rolled", "dice_pool_set", "dice_pool_observed"}:
        player = _player(result, str(actor))
        faces = [str(face) for face in payload.get("faces", [])]
        counts: dict[str, int] = {}
        for face in faces:
            counts[face] = counts.get(face, 0) + 1
        player["dice"] = counts
        total_value = payload.get("count", len(faces))
        player["dice_total"] = _nullable_count(total_value) if nullable else int(total_value)
    elif kind == "dice_spent":
        player = _player(result, str(actor))
        faces = [str(face) for face in payload.get("faces", [])]
        amount = int(payload.get("count", len(faces)))
        if nullable and player["dice_total"] is None:
            if amount < len(faces):
                raise ReplayError("Invalid spent dice count")
            # With an unknown total, do not claim a remaining face count.
            player["dice"] = {}
            validate_state(result)
            return result
        if not len(faces) <= amount <= player["dice_total"]:
            raise ReplayError("Invalid spent dice count")
        known = player["dice"]
        unknown = player["dice_total"] - sum(known.values())
        for face in faces:
            if known.get(face, 0) > 0:
                known[face] -= 1
                if known[face] == 0:
                    del known[face]
            elif unknown > 0:
                unknown -= 1
            else:
                raise ReplayError(f"Spent dice face not available: {face}")
        # Unidentified expenditures can consume any remaining face. Keep only
        # guaranteed lower bounds, rather than guessing which dice were spent.
        unidentified = amount - len(faces)
        if unidentified:
            player["dice"] = {
                face: count - unidentified
                for face, count in known.items() if count > unidentified
            }
        player["dice_total"] -= amount
    elif kind == "dice_generated":
        player = _player(result, str(actor))
        faces = [str(face) for face in payload.get("faces", [])]
        amount = int(payload.get("count", len(faces)))
        if amount < len(faces):
            raise ReplayError("Invalid generated dice count")
        _adjust_count(player, "dice_total", amount, nullable=nullable)
        for face in faces:
            player["dice"][face] = player["dice"].get(face, 0) + 1
    elif kind in {"damage", "healing"}:
        target_player = _player(result, str(payload["target_player"])).copy()
        # Reattach the copied player only after resolving its character.
        character = _resolve_character(target_player, payload.get("target_character"), nullable=nullable)
        amount = int(payload["amount"])
        if amount < 0:
            raise ReplayError("Damage or healing cannot be negative")
        if character is not None:
            if nullable and (character["hp"] is None or
                             (kind == "healing" and character["max_hp"] is None and amount > 0)):
                character["hp"] = None
            elif kind == "damage":
                character["hp"] = max(0, character["hp"] - amount)
            elif not nullable or amount > 0:
                character["hp"] = min(character["max_hp"], character["hp"] + amount)
            character["defeated"] = None if character["hp"] is None else character["hp"] == 0
        result["players"][str(payload["target_player"])] = target_player
    elif kind == "energy_changed":
        player = _player(result, str(payload["player_id"]))
        character = _resolve_character(player, payload.get("character_id"), nullable=nullable)
        if character is not None:
            if "value" in payload:
                character["energy"] = _nullable_count(payload["value"]) if nullable else int(payload["value"])
            else:
                _adjust_count(character, "energy", int(payload["delta"]), nullable=nullable)
    elif kind == "active_character_changed":
        player = _player(result, str(payload.get("player_id", actor)))
        character_id = str(payload["character_id"])
        _resolve_character(player, character_id, nullable=nullable)
        player["active_character"] = character_id
    elif kind == "auras_set":
        player = _player(result, str(payload["player_id"]))
        character = _resolve_character(player, payload.get("character_id"), nullable=nullable)
        if character is not None:
            character["auras"] = sorted({str(value) for value in payload.get("auras", [])})
    elif kind == "character_status_set":
        player = _player(result, str(payload["player_id"]))
        character = _resolve_character(player, payload.get("character_id"), nullable=nullable)
        if character is not None:
            _set_collection_item(character["statuses"], payload)
    elif kind == "combat_status_set":
        player = _player(result, str(payload["player_id"]))
        _set_collection_item(player["combat_statuses"], payload)
    elif kind == "summon_set":
        player = _player(result, str(payload["player_id"]))
        _set_collection_item(player["summons"], payload)
    elif kind == "support_set":
        player = _player(result, str(payload["player_id"]))
        _set_collection_item(player["supports"], payload)
    elif kind == "round_ended":
        player = _player(result, str(payload.get("player_id", actor)))
        player["ended_round"] = True
    elif kind == "match_ended":
        result["winner"] = payload.get("winner")
        result["phase"] = "finished"
    else:
        raise ReplayError(f"Unsupported event kind: {kind}")

    validate_state(result)
    return result


def validate_state(state: dict[str, Any]) -> None:
    nullable = state.get("schema_version") == 4
    if not (nullable and state["round"] is None) and int(state["round"]) < 0:
        raise ReplayError("Round cannot be negative")
    battle = state.get("battle")
    if battle is not None:
        index = battle.get("index", 0)
        if not (nullable and index is None):
            index = int(index)
            if index < 0 or (battle.get("active") and index < 1):
                raise ReplayError("Invalid battle index")
        total = battle.get("total")
        if total is not None and (int(total) < 1 or (index is not None and index > int(total))):
            raise ReplayError("Invalid battle total")
    for player_id, player in state["players"].items():
        for key in ("hand_count", "deck_count", "dice_total"):
            if nullable:
                _nullable_count(player[key])
            elif int(player[key]) < 0:
                raise ReplayError(f"{player_id}.{key} cannot be negative")
        if any(count < 0 for count in player["dice"].values()):
            raise ReplayError(f"Negative dice face count for {player_id}")
        if player["dice_total"] is not None and sum(player["dice"].values()) > player["dice_total"]:
            raise ReplayError(f"Known dice exceed total dice for {player_id}")
        for character in player["characters"].values():
            if nullable:
                for key, maximum in (("hp", "max_hp"), ("energy", "max_energy")):
                    value = _nullable_count(character[key])
                    upper = _nullable_count(character[maximum])
                    if value is not None and upper is not None and value > upper:
                        raise ReplayError(f"Invalid {key} for {player_id}.{character['id']}")
            else:
                if not 0 <= int(character["hp"]) <= int(character["max_hp"]):
                    raise ReplayError(f"Invalid HP for {player_id}.{character['id']}")
                if not 0 <= int(character["energy"]) <= int(character["max_energy"]):
                    raise ReplayError(f"Invalid energy for {player_id}.{character['id']}")
