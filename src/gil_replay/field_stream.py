"""Read-only observations and conservative before/after evidence for MCP consumers."""
from typing import Any

from . import phone_screens as s
from . import phone_widgets as w
from .live_table import observe_active_slot, observe_phone_dice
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
