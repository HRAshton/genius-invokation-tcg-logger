# Roadmap implementation and validation

This report supersedes the earlier review's scope statement. Batches 1–4
now have integrated passive observation paths in the stream and Replay v4.
Batch 5 has an offline evaluation path and a measured fixture baseline.
Real-game acceptance remains open. No full annotated match recordings were
available in the checkout and no Android device was connected during this work.

## Coverage

| Requirements | Implementation and remaining evidence |
| --- | --- |
| UI-01–03, CH-01–03, CH-05 | Existing field, control, numeric and character tracking. Fixed premature variable-row switching and retained independent positive aura observations. Localized controls and revival need real sequences. |
| CH-04 | Complete aura sets can be observed with an explicit reviewed strip profile. Unknown or conflicting positions abstain. Default recognition still provides positive-only icons. Real complete-strip calibration and removal/reapplication footage are needed. |
| EQ-01–03, ST-01–03 | Slot-bound item/status tracker, explicit presence/absence, optional artwork and count matching, and panel refinements. Calibrated item zones are required. Transfers are independent observed removal/appearance, with no inferred cause. |
| FLD-01, PNL-01–04 | Existing phone support/summon recognition plus catalog-backed support matching when a local artwork snapshot is available. Calibrated team-status zones and independently bound panels can refine state. Unsupported identities remain unknown. |
| CMB-01–03, FUS-01–02 | Optional calibrated damage/healing numbers, reaction and skill indicators are deduplicated and saved as visual evidence. Explicitly bound context can accompany confirmed HP changes. Indicator observations do not apply HP deltas or infer causal links. Replay v4 absolute HP remains authoritative. |
| Batch 5 | Optional observation annotations score per-kind precision, recall and explicitly selected unknown fields; policies may gate these metrics. Repeated runtime and numeric fixture comparisons below. Full-match empirical acceptance remains open. |

## Profiles and usage

`gil-logger stream SOURCE --out OUTPUT` runs the default passive path.
Optional `--item-profile`, `--observation-profile`, `--aura-profile` and
`--combat-profile` accept local JSON files. They require reviewed image crops
and geometry for the actual layout. No example coordinates are production
calibration. See [character items](character-item-profiles.md) and
[field and panels](field-panel-observation.md). The aura schema is
`gil.aura-calibration.v1` and requires complete positions and positive empty
references. The combat schema is `gil.combat-calibration.v1` and requires
independent anchors for any claimed source or target. See the corresponding
loaders for exact fields and limits. Profiles never initiate input.

For evaluation, add `expected.observations` entries with `kind`, `at_ms`,
`value` and optional `tolerance_ms` and `detector` to a version-1 annotation
fixture. `scored_observation_kinds` includes explicitly negative kinds.
`unknown_observation_paths` maps each kind to dot-separated paths relative to
the observation value. Missing and null fields count as unknown only for
these paths. Reports contain per-kind and per-video counts. Optional policy
`observation_targets` supports `min_precision`, `min_recall`,
`max_unknown_rate` and `min_expected`. Undefined metrics fail a requested
gate. Thresholds must be agreed after collecting a representative baseline.

The `benchmark` and `auto-log` commands accept the same `--item-profile`,
`--observation-profile`, `--aura-profile` and `--combat-profile` options as
`stream`. Benchmark reports include `inputs.calibration_sha256` when profiles
are supplied. The hash covers loaded calibration values and reference pixels.

## Measured baseline

Windows, Python 3.12, four analysis frames per second, proof reports off.
The runtime input is a 12-second synthetic slideshow of existing screenshots,
48 sampled frames, three fresh-process repeats. It is not a continuous match.
Input SHA-256
`b7f24b4938ef310eb0746a7066489e4bfcb21c50b523e5ad5a02c29c25f16a13`.

| Metric, median | Base `9b117cf` | Updated |
| --- | ---: | ---: |
| Elapsed seconds | 10.485 | 10.793 |
| Effective frames/s | 4.578 | 4.447 |
| Peak RSS, bytes | 237875200 | 286752768 |
| Processing realtime factor | 1.121 | 1.089 |

Both runs produced one expected bundle per repeat. The updated path loads
local artwork for support matching, increasing peak memory on this sample.
These measurements are sensitive to machine load and do not establish
full-match accuracy or throughput. The local catalog snapshot is optional.

The numeric reference matrix uses four annotated screenshots and five
synthetic size profiles. Native English scored 4 correct, 0 wrong, 23 missing;
native Russian scored 7 correct, 0 wrong, 0 missing. Baseline and updated
results matched. Most English reference layouts remain unreadable in this
matrix. Resizing and letterboxing do not constitute independent recordings.

## Remaining acceptance material

Collect full EN and RU matches with timestamps and resolution, including
multiple auras and verified empty strips, revival, non-active equipment,
shield/charge changes, field support/summon/team-status changes, detail panels
on both sides, visible damage/healing and reactions, rapid actions and PvE
layouts. Annotate visible facts and explicit unknowns. The included fixture
slideshow and synthetic tests cannot establish these empirical gates.
