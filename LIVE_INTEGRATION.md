# GIL and Gaja integration

GIL accepts RGB uint8 frames and never sends input. Gaja owns capture, taps,
strategy and combat rules. Its BGR boundary is `gil_bridge.py`. The package can
be installed independently using `pip install ./GIL`.

## Observations

- `phone_widgets` contains calibrated 772×360 turn, roll, result, confirmation,
  skill-row, HP, energy, Cryo aura and hand observations.
- `phone_screens` and `live_screens` recognize calibrated screen regions and
  enlarged panels. `card_vision` and `deck_vision` accept reference artwork and
  catalog data from the caller. No Gaja import is required.
- `encounter_ui` recognizes the Russian surrender menu and confirmation dialog
  from the recorded 772×360 frames in `GIL/tests/fixtures/encounter`.
  It reports visible control boxes. Missing anchors and other layouts remain
  unknown. The observations do not authorize input or confirm a match result.
- `field_stream.observe_field` combines roster evidence, active slot, dice,
  status, enemy readings, auras and optional calibrated zones. Its
  `verified_scope` lists the verified fields. Unknown values carry reasons.
  `transition` reports differences between verified endpoints without claiming
  which action caused them.
- `field_stream.observe_field_sequence(frames, **geometry)` accepts two or
  more fresh RGB frames. Dice positions, active slot, own status and enemy HP
  must agree across frames. Disagreements remain unknown. Callers should
  collect distinct capture timestamps and use the same roster geometry as
  `observe_field`. The returned `verified_scope` covers roster, active and
  dice only.
- `field_objects` accepts explicit zone and inspection references. Unknown
  occupied objects produce inspection requests. The host controls panel opening
  and closing. Object identity and usage counts require their own evidence.

## Spatial evidence

The stream logger accepts `--spatial-log` to write a local
`SESSION.spatial.ndjson` sidecar. Each frame records recognized regions in
original source pixels, with frame-local element IDs. Separate links refer
to the main replay's match ID, observation ID and event sequence. Missing
timestamps and unsupported regions remain unlinked. The sidecar is outside
the replay seal.

`observe_field(..., include_spatial=True)` exposes recognized phone-field
dice, characters, supports and summons in the same pixel format. The
`basis` field distinguishes calibrated slots and sample regions from detected
vertical card edges. These regions may help a controller choose coordinates.
They do not independently verify clickability or action success. Unknown
objects remain unknown. Navigation controls are available through
`encounter_ui.observe(..., sections=["controls"])`.

Spatial logging is opt-in because screen classification and per-frame writes
add processing time. Measure it on the target capture before enabling it
for a timed match.

## Limits

The phone geometry and several widget templates are calibrated to local
fixtures. The legacy skill-row matcher identifies one of three calibrated
rows. Arbitrary field objects, equipment, supports, summons, passive effects,
usage counters and additional aura types lack validated general detectors.
Uncalibrated zones remain unknown. Opponent hand contents remain hidden.

## Coverage and expansion

The phone readers currently use the 772×360 layout. The enemy regression
matrix in `tests/test_phone_enemy.py` checks ten recorded multi-card and
knockout frames against labeled HP and targets. Three additional cropped
single-card frames cover two readable HP values and one unreadable value.
These examples check regressions and do not establish accuracy on unseen
encounters. A visible shield marker can identify a shield count of 1 or 2 or
an explicitly clear marker. It does not identify an enemy artifact or prove
the absence of armor. Unreadable markers remain unknown.

Extend coverage by collecting labeled frames for each screen, layout, status
and transition, including negative examples and animation frames. Reuse
`field_stream` for observations, the catalog matcher for art, and the existing
multi-frame consensus for HP and shield evidence. Add a detector only when
the labeled examples establish its scope. Measure correct reads, incorrect
reads, abstentions and latency separately on held-out encounters. Keep input
authorization in Gaja and preserve unknown values throughout planning.

GIL's offline runner uses `unittest discover`. Define regression cases as
`unittest.TestCase` methods so they are included in the reported test count.

The external catalog snapshot has no verified game version. The host supplies
references from its own catalog and is responsible for provenance. No external
catalog artwork is bundled here.

## Offline checks

From the repository root, set `PYTHONPATH=GIL/src` and run
`python -B -m unittest discover -s GIL/tests -q`. Run Gaja tests with
`python -B -m pytest -q` and a workspace-local `--basetemp` if needed.

`GIL/tools/evaluate_gil_videos.py` samples saved videos without device access.
`video-sample-report.json` records eight samples per video. These are
unlabelled detector outputs, so the report measures coverage and abstention
only. It does not establish recognition accuracy.
