# Observation trace and visual recognition

## Compatibility and usage

The default `normal` stream output remains the existing Replay v4 bundle and
recovery journal. The optional trace is a separate, append-only
`<match-id>.trace.ndjson` file. It does not feed detectors or replay state.
Use a new output directory or match ID if a trace already exists.

```text
gil-logger stream recording.mkv --out runs/example --no-proof-report --trace-level detailed
gil-logger stream recording.mkv --out runs/debug --no-proof-report --trace-level debug
gil-logger trace runs/example/MATCH.trace.ndjson --kind state_update --format jsonl
gil-logger trace runs/example/MATCH.trace.ndjson --start-ms 1000 --end-ms 5000 --object player
```

`detailed` records semantic observations, UI views, tracker dispositions,
ledger decisions and state differences. `debug` also records per-frame
technical diagnostics and roster candidates. Debug output can grow quickly.
Neither mode stores frame pixels. The ordinary proof-report option remains
independent. The reader accepts an incomplete final line and rejects unknown
schema versions. Filters intentionally omit other records, including references.
Old Replay v4 files have no trace unless one was recorded.

## Trace schema 1

Each line contains `schema_version`, `match_id`, `id`, `seq`, `kind`,
`at_ms` and `recorded_at_ms`. Sequence is the append order and breaks timestamp
ties. Times use the source timeline. A ledger event can refer to an earlier
time than its recording time. Trace IDs are stable within a match. Ledger
observation IDs and event sequence numbers remain those of Replay v4.

| Kind | Meaning |
| --- | --- |
| `observation`, `observation_confirmed` | Semantic sample and a later sample referencing it |
| `ledger_observation`, `decision` | Ledger evidence or a tracker/ledger disposition, with available trace references |
| `ui_detected`, `ui_changed`, `ui_superseded`, `ui_closed`, `ui_censored` | Observed view instances and changes |
| `game_event`, `state_update`, `event_revision` | Existing ledger event, state difference, or identity correction history |
| `recognition_conflict`, `observation_gap` | Disagreeing slot candidates or a source gap |
| `session_started`, `session_ended`, `diagnostic` | Trace boundaries and optional technical data |

Unknown values are represented by null or omitted fields. A state difference
marked `knowledge` includes an unknown-to-known transition. Other differences
are marked `value` without asserting a physical cause. An identity correction
can refer back to an earlier identification. The original ledger is preserved.
Observation references can be absent when the source frame was unavailable.

The synthetic `tools/benchmark_trace.py --frames 1000` run measured
normal/detailed/debug p50 of 0.11/0.30/0.36 ms per repeated observation,
with trace sizes of 0/6,203/233,062 bytes. Python allocation peaks were
38/761/604 KB with tracemalloc enabled. Image analysis is excluded, and the
result does not characterize a changing full match or native memory.

Views start at first detection after match detection. Their intervals describe
the two confirming samples, and do not establish a click or the true opening
time. A missing panel detection alone does not close a view. A confirmed
unobscured six-slot board or an incompatible recognized screen can establish
closure. Views still present at the end are censored. Current detectors expose
one detail panel at a time, so nested panel identity and some PvE closures
remain unresolved. A trace starts at match detection and does not reconstruct
the preceding boundary-detection interval.

Supported UI observations include recognized phase templates, detail panel
types, card presentation, elemental tuning, action controls and action banners.
Panel types and targets depend on the existing calibration. Unrecognized
screens and hidden targets remain unknown.

## Recognition design and baseline

| Object | Localization and features | Interpretation and timing |
| --- | --- | --- |
| Character HP | Viewport/layout, calibrated badge ROI, grayscale or local high-pass glyphs | Slot-bound character tracker, existing whole-value fallbacks |
| Enemy HP | Card geometry and badge ROI, profile-specific glyphs | Digit scores and margins with abstention, enemy layout validation |
| Cards and portraits | Existing crop geometry and catalog visual index | Catalog matcher and roster consensus |
| Auras and dice | Existing color-sensitive ROIs and shape/context checks | Positive evidence or calibrated complete strips, temporal tracking |
| Items and field objects | Calibrated zones and reference comparisons | Item/field trackers and catalog-backed panel identity |
| Panels and controls | Geometric anchors, optional artwork matching | Panel tracker and observed UI lifecycle |

The numeric reader shares digit matching across existing enemy badge paths.
Font geometry remains profile-specific. The preprocessing module provides
local color, shape and number features and a frame-local cache. Candidate
CLAHE, top-hat, adaptive, Lab and HSV transforms are available for offline
comparison. No global color correction is applied.

Baseline `55c1520` passed 435 offline tests with one skip. On Windows/Python
3.12, `tools/compare_enemy_reader.py --baseline-ref 55c1520 --repeats 3`
compared four reference images at native, 640-wide and synthetic 720p
letterbox sizes. Across the labelled opponent HP fields each reader scored
9 correct, 0 wrong and 18 missing. Mean per-case p50 for the complete numeric
reader was 89.98 ms baseline and 91.58 ms candidate. This small sample and
timing variation do not establish a performance improvement.

`tools/evaluate_preprocessing.py` compares 29 existing reference tiles
leave-one-tile-out under synthetic lighting. Native grayscale scored
19 correct, 1 wrong, 9 unknown; high-pass scored 18, 2, 9. Synthetic glow
scored 18, 0, 11 and 16, 2, 11 respectively. Tiles may share source frames.
The experiment does not justify replacing existing profiles. No assets were
removed or added.

## Requirements and remaining work

| Requirements | Status |
| --- | --- |
| LOG-01–06, TRC-01–09, EXP-01–08 | Optional companion trace and CLI, versioned IDs, source times, partial trace reading and replay isolation. Trace collection begins at match detection. |
| JRN-01–07, UIL-01–09 | Semantic frames, tracker decisions, conflicts, gaps and conservative UI lifecycle are recorded. Full provenance for every fusion path and nested UI coverage remain incomplete. |
| REV-01–09 | Replay state diffs and identity correction history are recorded. General event correction and transactional recovery across both files remain open. |
| EXP-09, TST-01–14 | Streaming writes and bounded frame history are implemented. Synthetic replay equivalence and lifecycle tests exist. Long-session resource and real-match acceptance remain open. |
| BASE-01–06, PRE-01–08 | Baseline and local preprocessing comparison recorded. ROI quality metrics and local features exist. Independent layout and lighting coverage remains limited. |
| NUM-01–10 | Shared digit matching used by existing enemy badge paths. An opt-in masked-number reader supports variable widths and touching glyphs with ambiguity rejection. Migration of shields, costs, dice and combat numbers awaits independent font calibration. |
| VIS-01–08, TMP-01–08 | Existing color, catalog and temporal paths retained. Cross-family robustness and occlusion acceptance require independent examples. |
| TPL-01–07, EVAL-01–09 | Existing assets retained; comparison tools and tests cover the changed paths. Full asset-by-asset inventory, independent confusion matrices and performance budgets remain open. |

Next work is to instrument remaining fusion dispositions, measure trace growth
on long recordings, and validate digit segmentation and icon profiles against
independent data before enabling new recognition paths. Useful material is a
complete EN and RU match with overlapping panels, rapid changes, glow,
multi-digit PvE HP and timestamps for expected values. Keep private recordings
outside the repository until rights and privacy are reviewed.

An offline pass over the local 48-frame fixture slideshow produced identical
events, observations and player state in normal and detailed modes. Elapsed
times were 9.178 s and 9.285 s respectively; the trace contained 342 records
and 178,088 bytes. This is a synthetic slideshow and provides no full-match
accuracy or performance guarantee.

Roster decisions now retain vote evidence and reasons. Panel and combat-cue
tracker decisions and health context references are also traced.
`tools/evaluate_aura_stress.py` exercises synthetic lighting, clipping and
negative examples. Its self-reference results do not establish independent
real-match accuracy.

### Independent numeric evaluation

Use `python tools/evaluate_number_masks.py manifest.json --min-score 0.8 --min-margin 0.05`
with `PYTHONPATH=src`. Thresholds are examples and require calibration.
The manifest uses schema `gil.number-masks.v1`, with `templates` containing
`digit`, `episode` and `file`, and `samples` containing `expected`,
`episode` and `file`. Files are binary PNG foreground masks relative to
the manifest. Use null for negative examples. Training and evaluation episodes
must be disjoint. The report includes per-episode outcomes, false positives,
unknowns, latency and input hashes. Use genuinely separate recordings for
evaluation. The available review video is a fixture slideshow and cannot
establish independent game accuracy.

Character item `shield` and `uses` regions may opt into digit recognition
using `digits` instead of `references`. Supply `templates` mapping each
digit 0–9 to a list of local RGB crops of the region size, plus `threshold`
(grayscale intensity), `bright` (foreground polarity), `min_score` and
`min_margin`. Each template must contain one isolated digit. The caller
remains responsible for calibrating the region and validating the thresholds.
The existing reference mode remains the default.
