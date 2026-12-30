"""Conservative adapter for existing calibrated three-slot phone detectors."""
from __future__ import annotations

from typing import Any

import numpy as np

from . import phone_widgets as widgets
from .action_ui import observe_turn_hint
from .character_tracking import AURA_ELEMENTS, CharacterFact, Side
from .live_table import observe_active_slot
from .opponent_row import OpponentRow
from .phone_enemy import observe as observe_enemy
from .video_auras import read_aura
from .video_energy import read_energy

CENTERS = (307, 386, 465)
HP_X = (280, 358, 437)
ENERGY_X = (338, 415, 493)
UNKNOWN_CAPACITIES: tuple[int | None, ...] = (None, None, None)


def character_fact_region(fact: CharacterFact) -> list[float] | None:
    """Envelope of calibrated sample windows, not a detected object boundary."""
    if not 0 <= fact.slot < 3:
        return None
    own = fact.side == "player"
    x = HP_X[fact.slot]
    center = CENTERS[fact.slot]
    if fact.field == "hp" and fact.value == 0:
        box = (center-26, 245, center+26, 281) if own else (center-26, 67, center+26, 119)
    elif fact.field == "hp":
        box = (x-15, 198, x+15, 237) if own else (x-15, 35, x+15, 81)
    elif fact.field == "energy":
        x = ENERGY_X[fact.slot]
        box = (x-5, 208, x+5, 254) if own else (x-5, 48, x+5, 98)
    elif fact.field == "aura":
        box = (center-11, 179, center+11, 216) if own else (center-11, 19, center+11, 56)
    elif fact.field == "active":
        box = (center-30, 194, center-22, 204) if own else (x-15, 35, x+15, 81)
    else:
        return None
    left, top, right, bottom = box
    return [left/772, top/360, right/772, bottom/360]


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


def opponent_energy_facts(
    frame: np.ndarray,
    row: tuple[CharacterFact, ...],
    capacities: tuple[int | None, ...],
) -> tuple[CharacterFact, ...]:
    """Read energy on the reviewed three-slot opponent layout.

    Active cards move down 16 pixels. Empty pips must show the calibrated
    muted gold/brown color, not merely an arbitrary dark patch.
    """
    if not widgets.valid(frame) or len(capacities) != 3:
        return ()
    active = [fact.slot for fact in row if fact.side == "opponent" and fact.field == "active"]
    if len(active) != 1 or not 0 <= active[0] < 3:
        return ()
    facts = []
    for fact in row:
        if (
            fact.side != "opponent" or fact.field != "hp"
            or type(fact.value) is not int or fact.value <= 0
            or not 0 <= fact.slot < 3
        ):
            continue
        slot = fact.slot
        capacity = capacities[slot]
        if type(capacity) is not int or not 1 <= capacity <= 3:
            continue
        x = ENERGY_X[slot]
        top = 69 if slot == active[0] else 53
        centers = [(x, top + 12 * index) for index in range(capacity)]
        if not all(_opponent_pip_visible(frame, px, y) for px, y in centers):
            continue
        value = read_energy(frame, centers)["energy"]
        if type(value) is int and 0 <= value <= capacity:
            facts.append(CharacterFact("opponent", slot, "energy", value, capacity))
    return tuple(facts)


def _opponent_pip_visible(frame: np.ndarray, x: int, y: int) -> bool:
    tile = frame[y-4:y+5, x-4:x+5]
    if not np.ptp(tile, axis=(0, 1)).any():
        return False
    r, g, b = frame[y-2:y+3, x-2:x+3].mean((0, 1))
    charged = r > 205 and g > 175 and r - b > 45
    empty = 165 <= r < 195 and 145 <= g < 173 and 110 <= b <= 155 and r > g > b
    return bool(charged or empty)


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


def observe_character_frame(
    frame: np.ndarray, *, capacities: tuple[int | None, ...] = UNKNOWN_CAPACITIES,
    opponent_capacities: tuple[int | None, ...] = UNKNOWN_CAPACITIES,
    settled_opponent: bool = False, variable_opponent_layout: bool = False,
) -> tuple[tuple[CharacterFact, ...], OpponentRow | None]:
    """Read stable-slot facts and unbound PvE rows from the same detection."""
    if not widgets.valid(frame):
        return (), None
    local = bool(widgets.turn_indicator(frame))
    opponent = not local and settled_opponent and observe_turn_hint(frame) == "opponent"
    if not local and not opponent:
        return (), None
    if (
        (local and not widgets.settled_action_frame(frame))
        or widgets.card_panel(frame)
        or widgets.character_detail_panel(frame)
        or widgets.forced_selection(frame) is not None
    ):
        return (), None
    observation = observe_enemy(frame)
    unbound = OpponentRow.from_observation(observation, allow_three=variable_opponent_layout)
    if unbound is not None:
        unbound = unbound.with_portraits(frame)
    # A later three-card row in a variable encounter is not evidence
    # of the original fixed reference slots.
    enemy = () if variable_opponent_layout or unbound is not None else opponent_facts(observation)
    if opponent:
        # The opponent-turn gate has already confirmed stable field geometry.
        # Validate this row independently; a missing digit in one row
        # must not discard a fully observed row on the other side.
        active_enemy = [f.slot for f in enemy if f.field == "active"]
        if (
            sum(f.field == "hp" for f in enemy) != 3
            or len(active_enemy) != 1
            or not any(
                f.field == "hp" and f.slot == active_enemy[0]
                and isinstance(f.value, int) and f.value > 0 for f in enemy
            )
        ):
            enemy = ()
    facts = list(enemy)
    facts.extend(positive_aura_facts(frame, "opponent", enemy))
    facts.extend(opponent_energy_facts(frame, enemy, opponent_capacities))
    active = observe_active_slot(frame, CENTERS)
    slot = active["slot"]
    if not active["verified"] or type(slot) is not int or not 0 <= slot < 3:
        return tuple(facts), unbound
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
    return tuple(facts), unbound


def observe_character_state(
    frame: np.ndarray, *, capacities: tuple[int | None, ...] = UNKNOWN_CAPACITIES,
    opponent_capacities: tuple[int | None, ...] = UNKNOWN_CAPACITIES,
    settled_opponent: bool = False,
) -> tuple[CharacterFact, ...]:
    """Compatibility projection for consumers of stable character facts."""
    facts, _ = observe_character_frame(
        frame, capacities=capacities, opponent_capacities=opponent_capacities,
        settled_opponent=settled_opponent,
    )
    return facts
