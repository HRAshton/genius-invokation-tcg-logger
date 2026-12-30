# Character item calibration

`load_item_profile(path)` reads a local schema-v1 JSON profile. The caller
must establish a stable board, the character slot and the active slot on
the relevant side before observing a zone. Slot numbers are zero-based.
The coordinates below are illustrative only. They are not game calibration.

```json
{
  "schema_version": 1,
  "zones": [{
    "side": "player", "slot": 1, "required_active_slot": 0,
    "kind": "status", "key": "shield", "box": [10, 10, 12, 12],
    "occupied": "shield.png",
    "shield": {"box": [24, 10, 8, 8], "references": {"2": "two.png"}}
  }]
}
```

Boxes use `[x, y, width, height]` in the canonical 772×360 RGB frame.
Provide an `empty` crop to establish absence and an `occupied` crop to
establish presence. Either may be omitted. An unmatched crop stays unknown.
`shield` and `uses` are optional count regions with count-to-crop mappings.
Equipment zones use `kind` and `key` equal to `weapon` or `artifact`.
Optional `card_box` and `allowed_card_ids` enable catalog-backed artwork
matching when the caller supplies the corresponding artwork catalog and faces.
Status keys use lowercase ASCII letters, digits and underscores.

Images must be PNG or JPEG crops with the exact box dimensions, stored under
the profile directory. The loader rejects escaping paths, duplicate fields,
invalid geometry and oversized inputs. Supply separate zones for different
active-slot configurations. Missing active-slot evidence prevents observation.
Calibrate from annotated recordings and verify both presence and absence on
each side before enabling a profile for a real match.
