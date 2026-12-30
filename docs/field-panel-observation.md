# Field and detail-panel observations

`field_tracking.observe_phone_field(frame, board_verified=...)` reads the
existing calibrated phone support and summon regions. Set `catalog_support=True`
to add support IDs when the local artwork snapshot is available. A visual key
is a template label, not a catalog ID. `observe_calibrated_zones` also accepts
explicit zones for team statuses. Gate both readers on an unobscured board.
Unknown patches are omitted. They never establish an empty slot.

Feed the facts to `FieldTracker(max_gap_ms).push(at_ms, facts)`. Updates
confirm presence, identity and uses across adjacent frames. They describe
observed slot changes, with no inferred action or cause. Removal requires
positive empty evidence. Slots can move and do not establish persistent object
identity. Reset the tracker at a battle boundary.

`detail_panels.observe_panel(frame, specs, catalog=..., faces=...)` recognizes
existing character and generic card chrome without a profile. Other types
and fields require independently calibrated references. `PanelTracker` confirms
adjacent observations; closing a panel produces no action. A panel observation
without a verified target must never modify a particular character or object.
`catalog` and `faces` use the local artwork format accepted by `match_face`.
The field values are template matches, not OCR of descriptions.

## Local profiles

`observation_profile.load_observation_profile(path)` loads the following JSON
shape. Coordinates are `[x,y,width,height]` in the 772×360 canonical frame.
Image paths refer to exact-size local reference crops within the profile
directory. Values below illustrate the format and are not calibrated geometry.

```json
{
  "schema": "gil.observation-calibration.v1",
  "panels": [{
    "kind": "support",
    "anchors": [
      {"box": [10, 10, 20, 20], "image": "chrome-a.png"},
      {"box": [40, 10, 20, 20], "image": "chrome-b.png"}
    ],
    "fields": [{"name": "uses", "box": [70, 10, 20, 20],
      "templates": [{"value": 2, "image": "uses-2.png"}]}],
    "target": {"side": "opponent", "kind": "support", "slot": 0},
    "target_anchor": {"box": [100, 10, 20, 20], "image": "target.png"}
  }],
  "zones": [{"side": "opponent", "kind": "combat_status", "slot": 0,
    "box": [130, 10, 20, 20], "empty": "empty.png", "occupied": "occupied.png"}]
}
```

Panel kinds are `character`, `support`, `effect`, `action`, `skill` and `card`.
Optional fields are `hp`, `energy`, `status`, `equipment`, `cost`, `duration`
and `uses`. An optional `art_box` specifies full-card geometry for catalog
matching. Target slots are zero-based; character slots range from 0 to 2.
Target anchors must independently identify the selected object in the same
frame and may not overlap chrome anchors. Each zone needs at least one
positive reference. Use separate, reviewed recordings to validate profiles;
the example does not establish visual accuracy or coverage.
