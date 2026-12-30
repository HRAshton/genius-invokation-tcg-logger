"""Read-only observations and conservative before/after evidence for MCP consumers."""
from typing import Any

from . import phone_screens as s
from . import phone_widgets as w
from .live_table import observe_active_slot, observe_phone_dice, observe_phone_dice_sequence
from .phone_enemy import observe as enemy_observe


def observe_field(frame, *, centers=(307,386,465), roster=(), hp_x=(280,358,437),
                  energy_x=(338,415,493), capacities=(), roster_art=(), zones=(),
                  include_spatial=False):
    if not w.valid(frame):
        return dict(schema="gil.field.v2",verified=False,unknown={"frame":"layout_unknown"})
    active=observe_active_slot(frame,centers)
    bound=bool(roster and len(roster)==len(centers) and
               s.match_roster_art(frame,roster_art,centers))
    slot=active["slot"] if bound else None
    status=w.own_status(frame,slot,centers,hp_x,energy_x,capacities) if capacities else None
    dice=observe_phone_dice(frame)
    enemy=enemy_observe(frame[..., :])
    unknown={"field_objects":"inspection_required","passives":"inspection_required",
             "opponent_hand":"hidden"}
    from .field_objects import observe_zones
    objects=observe_zones(frame,zones)
    requests=[dict(side=r["side"],kind=r["kind"],box=r["box"],reason=r["reason"])
              for r in objects if r["state"]!="empty"]
    if objects and all(r["state"]!="unknown" for r in objects):
        unknown.pop("field_objects",None)
        if requests:
            unknown["object_identity"]="inspection_required"
    if not zones and (bound or w.turn_indicator(frame)):
        from .phone_objects import attach, observe_objects
        detail: dict[str, Any] = dict(unknown=unknown)
        attach(dict(unresolved=[], field_observation=detail), observe_objects(frame))
        objects, requests = detail['field_objects'], detail['inspection_requests']
    if not bound:
        unknown["roster"]="art_unverified"
    if slot is None:
        unknown["active"]="ambiguous_or_unbound"
    if not dice["verified"]:
        unknown["dice"]="ambiguous_slots"
    if status is None:
        unknown["status"]="geometry_or_capacity_unverified"
    result = dict(schema="gil.field.v2",verified=bool(bound and slot is not None and dice["verified"]),
                roster=list(roster) if bound else [],active_slot=slot,
                active_id=roster[slot] if slot is not None else None,
                dice=dice,status=status,enemy=enemy,auras=w.cryo_auras(frame,centers),
                field_objects=objects,inspection_requests=requests,unknown=unknown,
                verified_scope=["roster","active","dice"] if bound and slot is not None and dice["verified"] else [])
    if include_spatial:
        from .spatial import phone_field_elements
        result["spatial"] = phone_field_elements(result, centers)
    return result

def observe_field_sequence(frames, **geometry):
    """Read a short frame sequence, retaining only corroborated field facts."""
    frames = list(frames)
    if len(frames) < 2 or not all(w.valid(frame) for frame in frames):
        return dict(schema="gil.field.v2", verified=False,
                    unknown={"frames": "insufficient_or_invalid"})
    # Spatial evidence must reflect the final, corroborated facts below.
    result = observe_field(frames[-1], **{**geometry, "include_spatial": False})
    result["dice"] = observe_phone_dice_sequence(frames)
    from .phone_enemy import observe_sequence
    result["enemy"] = observe_sequence(frames)
    unknown = result["unknown"]
    if not result["dice"]["verified"]:
        unknown["dice"] = "unstable_or_unverified"
    if any(v is None for v in result["enemy"].get("foe", [])) or not result["enemy"].get("foe"):
        unknown["enemy_hp"] = "unstable_or_unverified"
    centers = geometry.get("centers", (307, 386, 465))
    slots = [observe_active_slot(frame, centers)["slot"] for frame in frames]
    art = geometry.get("roster_art", ())
    bound = bool(result.get("roster") and
                 all(s.match_roster_art(frame, art, centers) for frame in frames))
    if not bound or slots[0] is None or any(slot != slots[0] for slot in slots):
        result.update(active_slot=None, active_id=None, status=None)
        unknown["active"] = "unstable_or_unbound"
        if not bound:
            result["roster"] = []
            unknown["roster"] = "unstable_or_unbound"
    elif result.get("status") is not None:
        readings = [w.own_status(frame, slots[0], centers,
                    geometry.get("hp_x", (280, 358, 437)),
                    geometry.get("energy_x", (338, 415, 493)),
                    geometry.get("capacities", ())) for frame in frames]
        if any(row is None for row in readings):
            result["status"] = None
        else:
            result["status"] = dict(
                us=[values[0] if all(v == values[0] for v in values) else None
                    for values in zip(*(row["us"] for row in readings), strict=False)],
                energy=readings[0]["energy"] if all(row["energy"] == readings[0]["energy"]
                                                  for row in readings) else None)
        if result["status"] is None or None in result["status"]["us"]:
            unknown["status"] = "unstable_or_unverified"
    result["verified"] = bool(bound and result.get("active_slot") is not None and
                              result["dice"]["verified"])
    result["verified_scope"] = ["roster", "active", "dice"] if result["verified"] else []
    if geometry.get("include_spatial", False):
        from .spatial import phone_field_elements
        result["spatial"] = phone_field_elements(result, centers)
    return result

def transition(before,after):
    """Report observed changes without inferring an action or attributing its cause."""
    if before.get("schema")!="gil.field.v2" or after.get("schema")!="gil.field.v2":
        return dict(verified=False,unknown="schema_mismatch",changes={})
    if not before.get("verified") or not after.get("verified"):
        return dict(verified=False,unknown="unverified_endpoint",changes={})
    keys=("active_id","dice","status","enemy","auras","roster","field_objects")
    return dict(verified=True,changes={k:dict(before=before.get(k),after=after.get(k))
                                       for k in keys if before.get(k)!=after.get(k)},
                unknown={"cause":"requires_action_evidence"})
