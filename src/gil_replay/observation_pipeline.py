"""Adapters from verified board geometry to passive extended observations."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np

from .aura_strip import AuraStripCalibration, observe_aura_strip
from .character_item_vision import ItemZone, observe_character_items
from .character_items import ItemKind, ItemObservation
from .character_tracking import CharacterFact, Side
from .combat_cues import CombatCueObservation, CombatCueSpec, observe_combat_cues
from .detail_panels import PanelObservation, observe_panel
from .field_tracking import (
    FieldFact,
    FieldKind,
    FieldSlot,
    fuse_field_facts,
    observe_calibrated_zones,
    observe_phone_field,
)
from .observation_profile import ObservationProfile
from .visual_identity import CatalogVisualMatcher

AuraProfiles = dict[tuple[Side, int, bool], AuraStripCalibration]


@dataclass(frozen=True)
class ExtendedFrame:
    characters: tuple[CharacterFact, ...] = ()
    items: tuple[ItemObservation, ...] = ()
    field: tuple[FieldFact, ...] = ()
    panel: PanelObservation | None = None
    cues: tuple[CombatCueObservation, ...] = ()


def observe_extended(
    frame: np.ndarray, characters: tuple[CharacterFact, ...], *, board_verified: bool,
    items: tuple[ItemZone, ...] = (), profile: ObservationProfile | None = None,
    auras: AuraProfiles | None = None, matcher: CatalogVisualMatcher | None = None,
    cues: tuple[CombatCueSpec, ...] = (),
) -> ExtendedFrame:
    """Only read slot-bound regions with independently observed living slots.

    A panel may cover the board, so its independently calibrated target anchor
    is required before using any panel value for character or field state.
    """
    hp = {(f.side, f.slot) for f in characters if f.field == "hp"
          and type(f.value) is int and f.value > 0}
    active: dict[Side, int] = {}
    for side in ("player", "opponent"):
        slots = {f.slot for f in characters if f.side == side and f.field == "active"}
        if len(slots) == 1:
            active[side] = next(iter(slots))
    extra: list[CharacterFact] = []
    if board_verified and auras:
        for (side, slot, is_active), calibration in auras.items():
            if ((side, slot) in hp and side in active
                    and (active[side] == slot) == is_active):
                fact = observe_aura_strip(frame, side, slot, calibration)
                if fact is not None:
                    extra.append(fact)
    eligible = tuple(z for z in items if z.slot is not None and (z.side, z.slot) in hp
                     and z.required_active_slot is not None
                     and active.get(z.side) == z.required_active_slot) if board_verified else ()
    observed_items = observe_character_items(frame, eligible, active_slots=active)
    enriched: list[ItemObservation] = []
    for zone, item in zip(eligible, observed_items, strict=True):
        if (item.present and zone.card_box and zone.allowed_card_ids and matcher is not None):
            x, y, w, h = zone.card_box
            match = matcher.match(frame[y:y+h, x:x+w], entity_kind="card")
            if (match and match.entity_id in zone.allowed_card_ids
                    and match.entity_id in matcher.catalog.cards
                    and matcher.catalog.cards[match.entity_id].card_type == "equipment"):
                item = replace(item, card_id=match.entity_id)
        enriched.append(item)
    field = list(observe_phone_field(frame, board_verified=board_verified,
                                     catalog_support=matcher is not None))
    if matcher is not None:
        # The optional local artwork snapshot can differ from the pinned catalog.
        # Keep visual presence but never promote an unverified catalog ID.
        field = [replace(fact, card_id=None) if fact.card_id is not None and (
            str(fact.card_id) not in matcher.catalog.cards
            or matcher.catalog.cards[str(fact.card_id)].card_type != "support"
        ) else fact for fact in field]
    if profile is not None:
        field.extend(observe_calibrated_zones(frame, profile.zones, board_verified=board_verified))
    panel = (observe_panel(frame, profile.panels, visual_matcher=matcher)
             if profile and profile.panels else None)
    if (panel and panel.target and panel.kind == "character" and panel.target.kind == "character"
            and 0 <= panel.target.slot < 3):
        for name, value in panel.fields:
            if type(value) is int and value >= 0:
                if name == "hp":
                    extra.append(CharacterFact(panel.target.side, panel.target.slot, "hp", value))
                elif name == "energy":
                    extra.append(CharacterFact(panel.target.side, panel.target.slot, "energy", value))
            if name == "status" and isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,47}", value):
                enriched.append(ItemObservation(panel.target.side, panel.target.slot,
                                                "status", value, True))
            if name == "equipment" and isinstance(value, str):
                parts = value.split(":", 1)
                if len(parts) == 2 and parts[0] in ("weapon", "artifact"):
                    kind: ItemKind = "weapon" if parts[0] == "weapon" else "artifact"
                    record = matcher.catalog.cards.get(parts[1]) if matcher else None
                    card_id = parts[1] if record and record.card_type == "equipment" else None
                    enriched.append(ItemObservation(panel.target.side, panel.target.slot,
                                                    kind, kind, True, card_id))
    if (panel and panel.target and (
        panel.kind == "support" and panel.target.kind == "support"
        or panel.kind == "effect" and panel.target.kind in ("summon", "combat_status")
    )):
        uses: dict[str, Any] = dict(panel.fields)
        panel_record = matcher.catalog.cards.get(str(panel.card_id)) if matcher else None
        panel_card_id = (int(str(panel.card_id)) if panel.kind == "support" and panel_record
                         and panel_record.card_type == "support" and str(panel.card_id).isdigit() else None)
        count = uses.get("uses")
        field.append(FieldFact(FieldSlot(panel.target.side, cast(FieldKind, panel.target.kind), panel.target.slot),
                               True, panel_card_id, count if type(count) is int and count >= 0 else None))
    combat = []
    for cue in observe_combat_cues(frame, cues) if cues else ():
        combat.append(replace(cue,
            target=cue.target if board_verified and cue.target in hp else None,
            source=cue.source if board_verified and cue.source in hp else None))
    return ExtendedFrame(tuple(extra), tuple(enriched), fuse_field_facts(tuple(field)), panel,
                         tuple(combat))
