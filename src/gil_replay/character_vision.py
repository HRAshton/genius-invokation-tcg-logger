"""Conservative adapter for existing calibrated three-slot phone detectors."""
from __future__ import annotations

from typing import Any

import numpy as np

from . import phone_widgets as widgets
from .character_tracking import CharacterFact
from .live_table import observe_active_slot
from .phone_enemy import observe as observe_enemy

CENTERS = (307, 386, 465)
HP_X = (280, 358, 437)


def opponent_facts(observation: dict[str, Any]) -> tuple[CharacterFact, ...]:
    """Translate the living-index result into stable reference slots.

    Only the explicit knockout layout can map a shorter row to three slots.
    """
    hp = observation.get("foe", [])
    living = observation.get("living_slots")
    if not isinstance(hp, list) or observation.get("count") != len(hp):
        return ()
    if living is None:
        if len(hp) != 3:
            return ()
        living = [0, 1, 2]
    if (
        not isinstance(living, list)
        or not living
        or len(living) != len(hp)
        or any(type(slot) is not int or not 0 <= slot < 3 for slot in living)
        or living != sorted(set(living))
    ):
        return ()
    facts = [
        CharacterFact("opponent", slot, "hp", value)
        for slot, value in zip(living, hp, strict=True)
        if type(value) is int and value >= 0
    ]
    # Explicit knockout detection, not a missing card or unreadable number.
    if "living_slots" in observation:
        facts.extend(
            CharacterFact("opponent", slot, "hp", 0)
            for slot in range(3) if slot not in living
        )
    target = observation.get("enemy_target")
    if type(target) is int and 0 <= target < len(living) and hp[target] != 0:
        facts.append(CharacterFact("opponent", living[target], "active", 1))
    return tuple(facts)


def observe_character_state(frame: np.ndarray) -> tuple[CharacterFact, ...]:
    """Read visible facts on a positively identified settled phone field."""
    if not widgets.valid(frame) or not widgets.turn_indicator(frame):
        return ()
    if (
        not widgets.settled_action_frame(frame)
        or widgets.card_panel(frame)
        or widgets.character_detail_panel(frame)
        or widgets.forced_selection(frame) is not None
    ):
        return ()
    facts = list(opponent_facts(observe_enemy(frame)))
    active = observe_active_slot(frame, CENTERS)
    slot = active["slot"]
    if not active["verified"] or type(slot) is not int or not 0 <= slot < 3:
        return tuple(facts)
    gray = widgets.gray(frame)
    hp = [
        0 if widgets.defeated(frame, center) else widgets.hp(
            gray, HP_X[index], 209 if index == slot else 225
        )
        for index, center in enumerate(CENTERS)
    ]
    # Require a complete recognized local row before assigning reference slots.
    if all(type(value) is int and value >= 0 for value in hp) and hp[slot] > 0:
        facts.extend(
            CharacterFact("player", index, "hp", value) for index, value in enumerate(hp)
        )
        facts.append(CharacterFact("player", slot, "active", 1))
    return tuple(facts)
