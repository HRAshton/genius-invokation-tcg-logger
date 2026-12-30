"""Spatial evidence for recognized UI, with explicit coordinate provenance."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2

from .character_vision import character_fact_region
from .opponent_row import OPPONENT_ROW_REGION
from .presence import active_content_bounds
from .vision import (
    DICE_CENTERS,
    FIELD_DICE_FIRST_Y,
    FIELD_DICE_STEP_Y,
    FIELD_DICE_X,
    TEMPLATE_SPECS,
)


def source_crop(frame, viewport, content_bounds):
    """Mirror normalize_viewport's source rectangle in original frame pixels."""
    height, width = frame.shape[:2]
    bounds = content_bounds or active_content_bounds(frame)
    preserve = False
    source = viewport or (0, 0, width, height)
    if bounds is not None:
        x1, y1, x2, y2 = bounds
        aspect = (x2 - x1) / max(1, y2 - y1)
        ratio = ((x2 - x1) * (y2 - y1)) / (width * height)
        reference = abs(aspect / (960 / 444) - 1.0) <= 0.06
        if reference or ratio >= 0.75:
            source = bounds
            preserve = not reference and ratio >= 0.75
    x1, y1, x2, y2 = source
    w, h = x2 - x1, y2 - y1
    if w and h and not preserve:
        if w / h < 960 / 444:
            fitted = max(1, min(h, round(w / (960 / 444))))
            y1 += (h - fitted) // 2
            y2 = y1 + fitted
        elif w / h > 960 / 444:
            fitted = max(1, min(w, round(h * (960 / 444))))
            x1 += (w - fitted) // 2
            x2 = x1 + fitted
    return x1, y1, x2, y2


def frame_elements(canonical, *, phase, details, field_dice, presentation, roster,
                   hand, tuning, banner, crop, zoom, source_size, hand_count=None,
                   phase_score=None, controls=True, character_state=(), action_controls=(),
                   transition_band=None, opponent_row=None, transition_hint=None):
    """Project detector regions to source pixels. Regions are not inferred hitboxes."""
    height, width = canonical.shape[:2]
    x0, y0, x1, y1 = crop
    zw = max(1, min(width, round(width / (zoom or (1, 1))[0])))
    zh = max(1, min(height, round(height / (zoom or (1, 1))[1])))
    left, top = (width - zw) // 2, (height - zh) // 2
    elements: list[dict[str, Any]] = []

    def add(kind, region, *, slot=None, side=None, identity=None, basis="sample_region"):
        if not isinstance(region, (list, tuple)) or len(region) != 4:
            return
        a, b, c, d = map(float, region)
        # Undo unzoom_to_reference's centered placement before mapping to source.
        a, c = (a * width - left) / zw, (c * width - left) / zw
        b, d = (b * height - top) / zh, (d * height - top) / zh
        a, b, c, d = (max(0., min(1., v)) for v in (a, b, c, d))
        if c <= a or d <= b:
            return
        elements.append(dict(
            id=f"e{len(elements)}", kind=kind, slot=slot, side=side, identity=identity,
            basis=basis, canonical_region=list(region),
            source_box=[round(x0 + a * (x1 - x0), 3), round(y0 + b * (y1 - y0), 3),
                        round(x0 + c * (x1 - x0), 3), round(y0 + d * (y1 - y0), 3)],
        ))

    for spec in TEMPLATE_SPECS:
        if spec.label == phase:
            add("phase", spec.bounds, identity=phase)
    for kind, rows in (("starting_card", details.get("hand_cards") or []),
                       ("character", roster or []), ("hand_card", hand or [])):
        for row in rows:
            match = row.get("match") or {}
            region = row.get("region")
            layout = (details.get("post_mulligan_layout") or {}) if kind == "starting_card" else (
                hand_count or {} if kind == "hand_card" else {}
            )
            edges = layout.get("edge_positions") or []
            slot = row.get("slot")
            basis = "sample_region"
            if (region and type(slot) is int and slot >= 0 and len(edges) > slot+1
                    and edges[slot] < edges[slot+1]):
                region = (edges[slot], region[1], edges[slot+1], region[3])
                basis = "detected_vertical_edges"
            add(kind, region, slot=slot, side=row.get("actor_side"),
                identity=match.get("entity_id"), basis=basis)
    for kind, row in (("card_presentation", presentation), ("elemental_tuning", tuning)):
        if row:
            match = row.get("match") or {}
            add(kind, row.get("region"), side=row.get("actor_side"),
                identity=match.get("entity_id"))
    if phase in {"reroll", "roll_result"}:
        for i, (x, y) in enumerate(DICE_CENTERS):
            add("roll_die", (x-.040, y-.065, x+.040, y+.065), slot=i,
                identity=(details.get("faces") or [None] * 8)[i]
                if i < len(details.get("faces") or []) else None)
    if field_dice and field_dice.get("valid_layout"):
        for row in field_dice.get("slot_measurements", []):
            if row.get("visible"):
                i = row["position"]
                y = FIELD_DICE_FIRST_Y + FIELD_DICE_STEP_Y * i
                add("field_die", (FIELD_DICE_X-.008, y-.012, FIELD_DICE_X+.008, y+.012),
                    slot=i, identity=row.get("face"))
    if banner and banner.get("verified"):
        x = 89 if banner.get("side") == "left" else 480
        add("action_banner", (x/772, 86/360, (x+167)/772, 126/360),
            side=banner.get("side"), identity=banner.get("label"))
    for fact in character_state:
        add(f"character_{fact.field}", character_fact_region(fact),
            slot=fact.slot, side=fact.side, identity=fact.json_value(),
            basis="calibrated_sample_envelope")
    if opponent_row is not None:
        add("opponent_row", OPPONENT_ROW_REGION, side="opponent",
            identity=opponent_row.as_dict(), basis="unbound_row_envelope")
    if transition_band is not None:
        add("transition_band", (150/772, 167/360, 620/772, 193/360),
            identity=transition_band, basis="calibrated_band_appearance")
        if transition_hint is not None:
            elements[-1]["transition_hint"] = transition_hint.as_dict()
    for control in action_controls:
        count = len(elements)
        add(control.kind, control.region, slot=control.slot,
            side=control.turn_hint, identity=control.kind, basis="calibrated_control_appearance")
        if len(elements) > count:
            elements[-1]["state"] = control.state
    if controls:
        # These are calibrated control regions, not a general clickability test.
        from . import encounter_ui
        phone = cv2.resize(canonical, (772, 360), interpolation=cv2.INTER_AREA)
        ui = encounter_ui.observe(phone, sections=["controls"])
        for row in ui.get("controls", []):
            x, y, w, h = row["box"]
            add("control", (x/772, y/360, (x+w)/772, (y+h)/360),
                slot=row.get("index"), identity=row.get("kind"), basis="calibrated_control")
    return dict(phase=phase, phase_score=phase_score, source_size=list(source_size),
                source_crop=list(crop), zoom=zoom,
                coordinate_format="source_pixels_xyxy", elements=elements)


class SpatialLog:
    """Append frame records and links to ledger IDs as they become available."""
    def __init__(self, path: Path):
        self.stream = path.open("x", encoding="utf-8")
        self.frames: dict[int, dict[str, Any]] = {}
        self.cursors: dict[str, tuple[int, int]] = {}
        self.observation_elements: dict[tuple[str, str], list[str]] = {}

    def write(self, record):
        self.stream.write(json.dumps(dict(schema="gil.spatial.v1", **record),
                                     separators=(",", ":"), allow_nan=False) + "\n")
        self.stream.flush()

    def frame(self, at_ms, geometry):
        self.frames[at_ms] = geometry
        self.write(dict(record="frame", frame_id=at_ms, at_ms=at_ms, **geometry))

    def sync(self, match_id, writer):
        oi, ei = self.cursors.get(match_id, (0, 0))
        for obs in writer.observations[oi:]:
            frame = self.frames.get(obs["at_ms"])
            region = obs.get("region")
            def covered(element, region=region):
                if not isinstance(region, (list, tuple)) or len(region) != 4:
                    return False
                a, b, c, d = element["canonical_region"]
                return (region[0] <= a + .001 and region[1] <= b + .001 and
                        region[2] >= c - .001 and region[3] >= d - .001)
            candidates = (frame or {}).get("elements", [])
            if obs.get("kind") == "character_state" and isinstance(obs.get("value"), dict):
                value = obs["value"]
                candidates = [
                    e for e in candidates
                    if e["kind"] == f"character_{value.get('field')}"
                    and e["slot"] == value.get("slot")
                    and e["side"] == value.get("actor_side")
                    and e["identity"] == value.get("value")
                ]
            if obs.get("kind") == "opponent_row":
                candidates = [e for e in candidates if e["kind"] == "opponent_row"]
            ids = [e["id"] for e in candidates if covered(e)]
            self.observation_elements[match_id, obs["id"]] = ids
            self.write(dict(record="observation_link", match_id=match_id, observation_id=obs["id"],
                            frame_id=obs["at_ms"] if frame is not None else None, element_ids=ids))
        for event in writer.events[ei:]:
            frame = self.frames.get(event["at_ms"])
            refs = [dict(observation_id=ref, element_ids=self.observation_elements.get((match_id, ref), []))
                    for ref in event.get("evidence", [])]
            self.write(dict(record="event_link", match_id=match_id, event_seq=event["seq"],
                            frame_id=event["at_ms"] if frame is not None else None, evidence=refs))
        self.cursors[match_id] = len(writer.observations), len(writer.events)

    def close(self):
        self.stream.close()


def phone_field_elements(field, centers):
    """Project verified phone-field slots into the same source-pixel format."""
    from .live_table import PHONE_DICE_Y

    elements: list[dict[str, Any]] = []

    def add(kind, box, *, slot, side=None, identity=None):
        elements.append(dict(id=f"e{len(elements)}", kind=kind, slot=slot, side=side,
                             identity=identity, basis="calibrated_slot",
                             source_box=list(box)))

    dice = field.get("dice") or {}
    if dice.get("verified"):
        for i, face in enumerate(dice.get("slots") or []):
            if face is not None and i < len(PHONE_DICE_Y):
                y = PHONE_DICE_Y[i]
                add("field_die", (715, y-5, 725, y+5), slot=i, identity=face)
    for i, cid in enumerate(field.get("roster") or []):
        if cid is not None and i < len(centers):
            x = centers[i]
            add("character", (x-30, 201, x+30, 310), slot=i, side="ours", identity=cid)
    objects = field.get("field_objects") or {}
    if isinstance(objects, dict):
        for side, top in (("opponent", 33), ("ours", 201)):
            for row in objects.get(side) or []:
                slot, kind = row.get("slot"), row.get("kind")
                if kind not in ("support", "summon") or type(slot) is not int or not 1 <= slot <= 4:
                    continue
                x = (125 if kind == "support" else 539) + ((slot-1) % 2)*61
                y = top + ((slot-1) // 2)*65
                add(kind, (x+3, y+6, x+40, y+53), slot=slot, side=side,
                    identity=row.get("key"))
    elif isinstance(objects, list):
        for row in objects:
            box = row.get("box")
            if row.get("state") != "occupied" or not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            x, y, w, h = box
            add(row.get("kind"), (x, y, x+w, y+h), slot=None, side=row.get("side"))
    return dict(source_size=[772, 360], coordinate_format="source_pixels_xyxy",
                elements=elements)
