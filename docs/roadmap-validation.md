# Roadmap integration and local validation

## Base and status

Base: `main` at `e965b1ef9b0c09aa4b549fa462ecb092e515e3b1`.
The requested `gil-initial` ref was absent when inspected. The other
available branch, `fix/gil-review`, was 57 commits behind main and
5 ahead. The baseline GitHub push workflow was reported successful;
no baseline local run was available.
The first roadmap increment at `3501c2c26834414d25dd02b332edad2c442cf892`
passed Offline validation (run 52634811707).
The second increment at `b7fb2d15632428c5d5638637956d37cd18ae3237`
passed all six test jobs, distribution and mypy, but Ruff failed with
SIM102 in the recorder (run 52638156047). This increment fixes the
nested conditional without modifying any gate. The third increment at
`c517915c38eb728af65de9c7f5abd97b57016bb4` passed Offline validation
(run 52639578427).

This branch is an **incomplete Batch 1 candidate for local validation**,
not a completed roadmap or empirical validation report. It preserves
Replay v4 and the existing CI configuration. It performs no game input.

## Requirement inventory

| Requirements | Status and remaining work |
| --- | --- |
| OBS-01, OBS-02 | Existing template, geometry and Catalog recognition; reuse phone widget HP glyphs and enemy recognition. Broader localization/layout coverage unverified. |
| OBS-03, OBS-04 | Partial: stream samples the calibrated field and links changed state to timestamped ledger observations and optional proof frames. Character HP, energy, active and aura evidence now carries calibrated sample-window envelopes and spatial links matching side, slot, field and value. No continuous coverage during all phases or detail panels yet. |
| OBS-05–07 | New temporal confirmation, per-field abstention, no duplicate unchanged state, no combat cause attribution. Needs real sequence validation. |
| UI-01–03 | New text-independent gold/blue hourglass and paired skill-button appearance observations in FrameAnalysis and optional spatial logs. Existing phase templates and digit readers remain unchanged. Third/fourth buttons, other controls, phase matrix and RU coverage require further evidence. |
| CH-01 | HP integration for both three-slot rows in the supported context; both sides' active/standby energy uses catalog-bound 1–3 pip geometry and the existing video energy reader. Opponent geometry is calibrated on existing saved frames; broader layout coverage remains unverified. |
| CH-02 | Active slot reconciliation and stable positional mapping, including explicit opponent knockout layouts. Other layouts and opponent turns not yet covered. |
| CH-03 | Absolute observed HP=0 and positive recovery update existing defeated state; no inferred death on missing data. Full real revival sequence required. |
| CH-04 | The existing video aura reader now supplies positive slot-bound observations on both sides. Debounced evidence is linked to a no-op unresolved observation event, never to a complete aura-set update. Multi-icon completeness and confirmed removal remain open. |
| CH-05 | Existing Replay v4 absolute state, active-character and unresolved observation events are used, with evidence. Third increment CI passed including lint. Current UI increment requires full validation. |
| EQ-01–03, ST-01–03 | Existing enemy shield and equipment-related readers/tests are building blocks; continuous equipment identity, presence, status and counter reconciliation still required. |
| FLD-01, PNL-01–04 | Existing phone object/field observation and panel classification modules are building blocks; full two-sided Replay integration, identity refinement and counters remain pending. |
| CMB-01–03, FUS-01–02 | Replay supports combat events, but evidence-backed causal fusion is not implemented by this increment. Absolute HP changes deliberately do not emit damage or healing. |
| Batch 5 | Not run. Need annotated full EN/RU matches, environment details, baseline comparisons and metrics. |

## Scope and uncertainty

Action UI recognition uses the existing gold hourglass detector plus
blue glyph color/geometry, and a pair of calibrated circular skill-button
regions. Bright and dim appearances are recorded as active/inactive in
FrameAnalysis and optional spatial output, not asserted as clickability.
No turn or phase event is synthesized from a transient hourglass or
button appearance. The blue indicator was reviewed on `2-85` and
`7-after`; the paired buttons on `7-before` and `7-after`.
The third/fourth button states and other layouts remain unknown. The
opponent-turn character update gate is intentionally unchanged: existing
blue-hourglass examples contain transitions or card animations. Need
settled opponent-turn sequences without overlays to validate the gate.


The new adapter uses the existing reference phone layout (772x360) after
the standard stream normalization, only when the non-tall, non-zoomed
field has positive local turn and settled-action indicators. Card and
character detail panels and forced selection are excluded. A local
three-slot row needs all three HP/knockout readings and one raised
living card; an ambiguous row abstains. Opponent two- or four-card
layouts are not mapped to the three-slot roster. A shorter living
row is only mapped when the existing knockout detector explicitly
provides living slot indices.

The match-local tracker requires identical per-field facts on two
distinct adjacent timestamps. Missing or conflicting facts break
confirmation rather than erasing known state. The recorder compares
confirmed values against the current replay, records evidence only for
changes, and clears opponent candidates at battle reset. The 0.8
ledger confidence is a fixed engineering convention, not a measured
probability. Frame scaling and false-positive rates still require
real recordings. Rapid actions between samples may be missed.

For energy on either side, capacity comes from the pinned catalog entry of a
previously identified reference slot. The adapter uses the reviewed
active and standby pip centers; unknown capacity, defeated characters,
ambiguous colors and flat masked regions abstain. Capacity is part of
the temporal candidate and is checked again before emission. The
catalog value selects the sampling geometry; it is not written as a
visually observed maximum. Non-uniform overlays and catalog identity
corrections need further empirical validation. Opponent standby pips
are sampled at y=53, active pips at y=69, with 12-pixel spacing.
The opponent adapter requires positive living HP, unique active geometry,
known capacity, non-flat patches and calibrated gold/brown pip colors.
Coordinates and color means were checked directly on existing
`5-85` and `5-40` recorded PNG fixtures; new regression tests use both.
These are not full-match or held-out empirical checks. The evidence
region is a conservative envelope of possible sample windows, not a
precise object boundary; synthetic recorder calls without frames have
no region. Optional spatial output links only matching facts.

Aura matching samples the calibrated icon center for a living slot
and its active/standby position. It confirms a single positive icon,
not a complete set, and emits an `observation_unresolved` event with
`scope: positive_only` and a timestamped observation. This does not
mutate the Replay v4 `auras` field. Repeated matching icons are
deduplicated; disappearance, reapplication of the same element and
coexisting icons cannot be distinguished with the present evidence.
Opponent aura deduplication resets on confirmed new battles.

## Local checks

Use Python 3.11–3.13 (3.11 for matching lint/type/distribution jobs).
Install FFmpeg/ffprobe for actual decoder smoke tests. Run from the
repository root in a fresh virtual environment.

```bash
git fetch origin
git switch --track origin/feat/roadmap-tracking
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pip check
export GIL_CATALOG_OFFLINE=1
export GIL_CATALOG_NPM_CHECK=0
python -B -m unittest discover -s tests -p 'test_character*.py' -v
python -B -m unittest discover -s tests -p test_action_ui.py -v
python -B -m unittest discover -s tests -p test_replay_v4.py -v
python -B -m unittest discover -s tests -v
python -m ruff check src tests tools
python -m mypy src/gil_replay
python tools/check_assets.py
```

On PowerShell activate with `.venv\Scripts\Activate.ps1` and set
`$env:GIL_CATALOG_OFFLINE = '1'` and `$env:GIL_CATALOG_NPM_CHECK = '0'`
instead of export. If the branch already exists locally, use
`git switch feat/roadmap-tracking` instead.

For the distribution checks (after installing FFmpeg):

```bash
ffmpeg -version
python -B -m unittest discover -s tests -p test_runtime_benchmark.py -v
python -m build
python -m twine check dist/*
python tools/check_distribution.py dist
```

For the existing isolated runtime dependency audit on Linux:

```bash
python -m venv /tmp/gil-roadmap-audit
/tmp/gil-roadmap-audit/bin/python -m pip install .
/tmp/gil-roadmap-audit/bin/python -m pip check
/tmp/gil-roadmap-audit/bin/python -m pip freeze --exclude gil-replay > /tmp/gil-roadmap-requirements.txt
python tools/audit_prototype.py /tmp/gil-roadmap-requirements.txt
```

The audit needs advisory service access. Use a provisioned local
catalog and `GIL_LOCAL_CATALOG_DIR` plus `GIL_REQUIRE_CATALOG_TESTS=1`
for strict catalog fixture runs. Missing or skipped fixtures are not
a pass for empirical coverage. Do not lower gates to make the branch
green.

## Required empirical inputs

- Full uncut EN and RU matches with original resolution, FPS and platform.
- Both teams' active switches, standby HP changes, energy pip layouts
  and elemental aura icons; include opponent turns and rapid animations.
- Three-slot knockout/revival, temporary occlusion, and a match starting
  mid-game; additionally capture 1-, 2- and 4-slot PvE layouts.
- Later batches: equipment targeting a standby character, replacement
  and removal, shields and charges, healing, summons/supports, detail
  panels opened manually on both sides.

Annotate observed slot, timestamp and visible field (unknown if
unreadable). Record precision, false positives, misses, unknown-value
rate and processing FPS per detector on baseline and candidate.
Do not claim accuracy or define mandatory numeric thresholds before
baseline measurements.

## Checks not performed in the authoring environment

The environment could read and write repository objects using the
GitHub connector, but direct git clone failed because github.com could
not be resolved. The complete working tree and dependencies remain unavailable for
local execution. Selected binary fixtures can be inspected through
GitHub's connector. In the second increment the character tracker was copied from its Git blob and its
Git object hash verified. Four isolated local Python 3.13 checks passed
(distinct adjacent samples, conflicts/reset, capacity changes, aura
confirmation/order). These are component checks, not a complete
repository or fixture run. Ruff and mypy are not installed locally.
The new regression tests, full suite, quality and distribution checks
and empirical recordings require a real checkout or CI. Do not merge
until required gates pass.
