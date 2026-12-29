"""Conservative adapter for existing calibrated three-slot phone detectors."""
from __future__ import annotations

from typing import Any

import numpy as np

from . import phone_widgets as widgets
from .character_tracking import AURA_ELEMENTS, CharacterFact, Side
from .live_table import observe_active_slot
from .phone_enemy import observe as observe_enemy
from .video_auras import read_aura
from .video_energy import read_energy

CENTERS = (307, 386, 465)
HP_X = (280, 358, 437)
ENERGY_X = (338, 415, 493)
UNKNOWN_CAPACITIES: tuple[int | None, ...] = (None, None, None)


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


def local_energy_facts(
    frame: np.ndarray,
    active_slot: int,
    health: tuple[int, ...],
    capacities: tuple[int | None, ...],
) -> tuple[CharacterFact, ...]:
    """Use the reviewed active/standby pip centers, never a guessed capacity."""
    if (
        not widgets.valid(frame) or not 0 <= active_slot < 3
        or len(health) != 3 or len(capacities) != 3
    ):
        return ()
    facts = []
    for slot, (x, hp, capacity) in enumerate(zip(ENERGY_X, health, capacities, strict=True)):
        if hp <= 0 or type(capacity) is not int or not 1 <= capacity <= 3:
            continue
        top = 213 if slot == active_slot else 225
        centers = [(x, top + 12 * index) for index in range(capacity)]
        # A flat/blank masked pip region is not evidence of an empty pip.
        if any(not np.ptp(frame[y-4:y+5, px-4:px+5], axis=(0, 1)).any()
               for px, y in centers):
            continue
        result = read_energy(frame, centers)
        value = result["energy"]
        if type(value) is int and 0 <= value <= capacity:
            facts.append(CharacterFact("player", slot, "energy", value, capacity))
    return tuple(facts)


def positive_aura_facts(
    frame: np.ndarray, side: Side, row: tuple[CharacterFact, ...],
) -> tuple[CharacterFact, ...]:
    """Read at reviewed icon centers; a match is positive evidence only.

    A missing, unrecognized, or additional icon is not evidence of removal.
    Only slots with positively observed living HP and a unique active slot
    have sufficiently bound geometry for this adapter.
    """
    active = [fact.slot for fact in row if fact.side == side and fact.field == "active"]
    if len(active) != 1:
        return ()
    facts = []
    for fact in row:
        if (
            fact.side != side or fact.field != "hp"
            or type(fact.value) is not int or fact.value <= 0
            or not 0 <= fact.slot < 3
        ):
            continue
        is_active = fact.slot == active[0]
        y = (190 if is_active else 205) if side == "player" else (45 if is_active else 30)
        result = read_aura(frame, CENTERS[fact.slot], y)
        element = result["element"]
        if isinstance(element, str) and element in AURA_ELEMENTS:
            facts.append(CharacterFact(side, fact.slot, "aura", element))
    return tuple(facts)


def observe_character_state(
    frame: np.ndarray, *, capacities: tuple[int | None, ...] = UNKNOWN_CAPACITIES,
) -> tuple[CharacterFact, ...]:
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
    enemy = opponent_facts(observe_enemy(frame))
    facts = list(enemy)
    facts.extend(positive_aura_facts(frame, "opponent", enemy))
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
        health = tuple(int(value) for value in hp)
        own = (
            *(CharacterFact("player", index, "hp", value) for index, value in enumerate(health)),
            CharacterFact("player", slot, "active", 1),
        )
        facts.extend(own)
        facts.extend(local_energy_facts(frame, slot, health, capacities))
        facts.extend(positive_aura_facts(frame, "player", own))
    return tuple(facts)
