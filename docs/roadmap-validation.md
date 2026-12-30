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
(run 52639578427). The fourth increment at
`f915cd5d2cf6840c2da6ddcc670ad3b2d8b050be` passed Offline validation
(run 52719273592). The fifth increment at
`6d5d9150229e749ebbf99fb2e4359e2c9d757cdc` passed Offline validation
(run 52721475283). The sixth increment at
`e7f202cd6eaf95738901138d3b0a51542f152272` passed Offline validation
(run 52722211237). Seventh increment `2c89ab6` passed all six test
jobs, distribution and mypy; Ruff failed on two SIM300 conditions in
the angle masks (run 52723578756). This increment replaces those
comparisons with equivalent NumPy ufuncs without changing CI. Eighth
increment `f12ed1b` passed Offline validation (run 52725742091).
Ninth increment `2700b22` passed Offline validation (run 52726872947).
Tenth increment `83710b2` passed Offline validation (run 52727824383).
HEAD `24c896f` passed Offline validation (run 52729421785).
Per the user's updated workflow, missing local/empirical verification
is recorded as deferred rather than blocking the next implementation item.

This branch is an **incomplete Batch 1 candidate for local validation**,
not a completed roadmap or empirical validation report. It preserves
Replay v4 and the existing CI configuration. It performs no game input.

See [Batch 1 checklist](batch-1-checklist.md) for the implementation
estimate, explicit fixture gaps and acceptance criteria.

## Requirement inventory

| Requirements | Status and remaining work |
| --- | --- |
| OBS-01, OBS-02 | Existing template, geometry and Catalog recognition; reuse phone widget HP glyphs and enemy recognition. Broader localization/layout coverage unverified. |
| OBS-03, OBS-04 | Partial: stream samples the calibrated field and links changed state to timestamped ledger observations and optional proof frames. Character HP, energy, active and aura evidence now carries calibrated sample-window envelopes and spatial links matching side, slot, field and value. No continuous coverage during all phases or detail panels yet. |
| OBS-05–07 | New temporal confirmation, per-field abstention, no duplicate unchanged state, no combat cause attribution. Needs real sequence validation. |
| UI-01–03 | Gold/blue hourglass and three-/four-button appearance observations, selection-confirm icon with existing selection context, and text-independent central transition band appearance are exposed in FrameAnalysis/spatial output. Recorded RU fixtures cover dim third/fourth buttons and a charged fourth button. The glow-aware classifier and positive empty-left-board guard are added for UI-01c. UI-01d adds selection/switch confirmation and end-round prompt appearance using existing calibrated templates, with independent brightness and unknown states. Real active third examples, real disabled/switch/end prompt sequences, EN switch/end recognition, exact transition semantics and full RU/EN sequences remain open. |
| CH-01 | HP integration for both three-slot rows in the supported context; both sides' active/standby energy uses catalog-bound 1–3 pip geometry and the existing video energy reader. Opponent geometry is calibrated on existing saved frames; broader layout coverage remains unverified. |
| CH-02 | Active slot reconciliation and stable positional mapping, including explicit opponent knockout layouts. A stricter opponent-turn path requires blue/dim controls and adjacent low-motion samples, then validates each readable row independently; a missing row does not discard the other. Actual settled-opponent sequences and other layouts remain unverified. |
| CH-03 | Absolute observed HP=0 and positive recovery update existing defeated state; no inferred death on missing data. Full real revival sequence required. Variable one-, two-, three- and four-card opponent rows retain debounced screen-order evidence plus provisional adjacent unique portrait tracks. Canonical identity across gaps and real calibration remain open. |
| CH-04 | The existing video aura reader now supplies positive slot-bound observations on both sides. Debounced evidence is linked to a no-op unresolved observation event, never to a complete aura-set update. Positive elements are deduplicated per slot observation lifetime, not merely against the last icon. Confirmed defeat resets this evidence cache, without asserting removal. Typed complete-set facts now support temporal confirmation and the existing Replay v4 `auras_set` event, including empty sets and subsequent reappearance. The visual full-strip detector remains open; current readers still emit only positive single icons. |
| CH-05 | Existing Replay v4 absolute state, active-character and unresolved observation events are used, with evidence. Previous HEAD 24c896f passed CI; current PvE regression tests require CI. |
| EQ-01–03, ST-01–03 | Existing enemy shield and equipment-related readers/tests are building blocks; continuous equipment identity, presence, status and counter reconciliation still required. |
| FLD-01, PNL-01–04 | Existing phone object/field observation and panel classification modules are building blocks; full two-sided Replay integration, identity refinement and counters remain pending. |
| CMB-01–03, FUS-01–02 | Replay supports combat events, but evidence-backed causal fusion is not implemented by this increment. Absolute HP changes deliberately do not emit damage or healing. |
| Batch 5 | Not run. Need annotated full EN/RU matches, environment details, baseline comparisons and metrics. |

## Scope and uncertainty

The unbound PvE row adapter consumes the same existing enemy detector
as the stable three-slot path. A row of one, two or four cards without
explicit knockout mapping is retained as a timestamped `opponent_row`
observation and no-op `observation_unresolved` event after two identical
adjacent samples. Positions are screen order, not persistent character
IDs. Missing HP remains null. Row changes never emit defeat, damage,
active-character changes or create roster entries. The row tracker resets
on a new battle. Tests cover existing one/two/four-card fixtures and
synthetic temporal transitions. Fixed three-slot opponent identity candidates are suppressed when an
unbound row is observed in the same frame. Persistent variable-layout
binding still needs separate work; no claim is made for unknown layouts.

Synthetic letterbox tests use recorded EN/RU frames normalized to the
existing reference aspect. They verify preservation of normalized
pixels and control observations, not real desktop or resolution accuracy.


Action UI recognition uses the existing gold hourglass detector plus
blue glyph color/geometry, and a pair of calibrated circular skill-button
regions. Bright and dim appearances are recorded as active/inactive in
FrameAnalysis and optional spatial output, not asserted as clickability.
No turn or phase event is synthesized from a transient hourglass or
button appearance. The blue indicator was reviewed on `2-85` and
`7-after`; the paired buttons on `7-before` and `7-after`.
Dim third/fourth button geometry is calibrated on `phone-fischl` and
`phone-rhodeia` Russian fixtures using continuous muted rims and radial
contrast. The selection-confirm icon is checked in existing selection
context; no new text dependency is introduced for skill buttons or
transition bands. Gold/blue/muted central bands are appearance hints,
not canonical phase labels. They block character updates while visible.
The real recorded `phone-enemy-kenki-19` fourth skill has a bright
icon but a blue outer glow: gold occupancy 0.208, bright inner fraction
0.515, minimum muted rim sector 0.453, and inner/outer radial peaks
approximately 36/40 RGB intensity units. The new conservative active
branch uses these independent shape/color cues. A three-button row
requires positive teal background in the left sample (at least 85%
of pixels), rather than mere failure to recognize a fourth button.
The rightmost button may be unknown without changing other indices.
Test cases include original mixed rows, left/right masking, and clearly
labeled synthetic relocation of the charged icon. Real active third
buttons are still needed, as are switch/end controls. WIP remains UI-01c.
The opponent-turn path is admitted only with the blue indicator and
both anchor buttons dim (and every other observed button dim), two adjacent samples with low motion across
both character rows, no recognized card/tuning/skill-banner animation,
and complete recognized HP/active rows. The ordinary character fact
tracker still requires two adjacent facts; unknown frames break
confirmation. The stability thresholds are conservative engineering
defaults, not measured quality gates. Tests use a synthetic composite
of recorded `7-before` and `7-after`, and recorded transition negatives.
A real stable blue-hourglass sequence is still required.


The new adapter uses the existing reference phone layout (772x360) after
the standard stream normalization, only when the non-tall, non-zoomed
field has positive local turn and settled-action indicators, or the
stricter opponent stability gate above. Card and character detail panels
and forced selection are excluded. A local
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

## Complete aura set contract

`CharacterFact(side, slot, "aura_set", tuple(sorted(elements)))` is
reserved for a positively verified complete visible set. The empty tuple
means confirmed absence; an omitted fact means unknown. Two adjacent
identical samples are required. Conflicting full sets or contradictions
with positive-only icons abstain. Matching positive evidence is
subsumed by a complete set. Replay uses existing `auras_set` events with
JSON arrays, and resets the positive-evidence cache to the confirmed set.
No damage, reaction, or application action is inferred. This contract
is exercised by synthetic tests only: no production visual adapter yet
claims completeness, and no uncalibrated region is fabricated.

Need real sequences of a single aura, multiple simultaneous icons on the
same slot, a verified clear strip after removal, and reappearance of
the same element on both sides. Include occlusions and transitions.
The five existing template classes are cryo, hydro, pyro, electro and
dendro; no additional icon geometry or absence threshold is guessed.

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
python -B -m unittest discover -s tests -p test_opponent_field_stability.py -v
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


This increment: four isolated synthetic tests of the copied stability
class passed locally (motion, gap/duplicate timestamp, blocked/missing
UI, conflicting/incomplete controls). The repository regression suite
and lint/type gates were not executable in the local environment.

Complete-set contract increment: copied the exact character tracker blob
`6f312caf84f47a9ea9a26579cf2ee738962a9c46` into an isolated local Python
module and verified its Git hash. Five component tests passed: unknown
versus empty, invalid sets, conflicts, JSON arrays, reset/order. The
repository-wide regression suite, including the new recorder integration
test, and Ruff/mypy were not run locally because a checkout is blocked by
DNS and the lint/type executables are unavailable. CI is required.

UI extension validation: inspected original EN/RU PNG fixtures through
GitHub and measured ring color occupancy/radial luminance and four
side-window RGB means in decoded pixels. The recorded fixture tests and
full CI are pending. Local `git ls-remote` still fails to resolve
`github.com`; Ruff and mypy are unavailable locally. No local suite pass
is claimed for this increment.

PvE/scale increment: the recorded enemy fixture expectations reuse the
existing passing enemy detector regression matrix. New adapter, recorder
and synthetic letterbox tests have been authored but not executed locally;
the complete project checkout remains unavailable. Current CI is required.

UI-01c validation: inspected original fixture pixels through the connector
and calculated the relevant ring/inner fractions and radial means.
New regression tests are authored, not executed locally. Full checkout
and local lint/type tools remain unavailable. No acceptance result is
claimed for the new HEAD until CI and required real examples are present.

UI-01d: confirm shape is matched separately from the rendered brightness
of the aligned template. A positive template with ambiguous brightness
is unknown, not inactive. Existing Russian switch/end label templates
provide context; a switch requires a unique corroborated portrait and
the confirm icon supplies its appearance. A visible end-round prompt
is not an end-round action or evidence of input acceptance. Switch
confirmation blocks character-state updates while selected. Synthetic
brightness transformations and template compositions exercise the
branches; real inactive/switch/end samples and non-Russian templates
remain deferred. New full tests are not run locally (checkout unavailable).

UI-02d: the structured transition hint preserves both announced side
and current observed hourglass, as these disagree legitimately in
recorded `2-85` and `2-130`. Muted bands such as `2-205` require a
positive upstream phase template or selection control; without it the
hint remains unknown. The new hint is diagnostic, not a new Replay
phase/priority authority. The analyzer also samples the recognized end
and localized phase-banner contexts without permitting character-state
updates there. New recorded-frame/conflict/spatial tests are authored;
full local testing and the real EN/RU transition matrix are deferred.

UI-03d: `gil_replay.numeric_validation` provides an offline annotated
numeric regression matrix with four existing EN/RU reference fixtures
and five native/resized/letterboxed profiles. It evaluates HP, selected
energy fields, dice total and the available battle counter using
existing recognition paths. Fixture capacities are annotation inputs,
not inferred character identities; OCR is disabled for reproducibility.
Each labelled value is counted as correct, wrong or missing; unlabelled
outputs are reported separately. The report is intentionally diagnostic
rather than a threshold gate. Run from the project root:

```sh
PYTHONPATH=src python -m gil_replay.numeric_validation --output build/numeric-validation.json
```

The new report and regression tests were not executed locally; synthetic
transforms do not establish real resolution or localization coverage.

CH-02d: after the existing stability gate, the two character rows are
validated independently. The opponent row requires all three HP values,
a unique active slot and positive living HP for that slot. The local row
retains its complete HP and active geometry check. Failure on either
side does not discard the other, and the existing fact tracker breaks
confirmation only for facts absent from an adjacent sample. Unbound PvE
observations retain their separate temporal confirmation. No animation
or missing-digit reading is converted into damage, defeat or a switch.
New synthetic regression tests are prepared; real opponent sequences and
local full test execution are deferred.

CH-03c: a confirmed stable-slot HP transition from zero to positive is
marked `transition: observed_revival`, with `previous_hp: 0`, in the
existing `character_state_observed` payload and linked observation.
This is evidence of observed recovery, not its mechanism. The Replay
state reducer is unchanged. Explicit zero or conflicting HP suppresses
same-slot living facts before consensus; energy is not updated while
the slot is confirmed defeated. Active selection still requires its
own positive observation. Both-side synthetic sequence tests are
prepared; real revival footage and execution of new tests are deferred.

CH-03d: `PortraitTrackBinder` samples aligned artwork regions (12x16 RGB
vectors). A track links only adjacent readable rows with mutually unique
low-distance portrait matches, separated from competing portraits by a
margin. The thresholds (12 mean absolute RGB difference and 6 margin)
are engineering defaults, not measured accuracy. Duplicate portraits,
missing regions and gaps terminate or prevent association; new tracks
never imply a defeat or spawn. The track IDs and crop digests are retained
in existing no-op Replay row evidence; they do not create catalog IDs
or canonical character state. After a variable row is detected, the
recorder suppresses fixed-slot opponent observations until battle reset,
including a subsequent three-card row. The battle-transition frame is
excluded from opponent identity updates. Synthetic regression tests cover
count changes, reordering, duplicate portraits, gaps and Replay output.
New tests were not run locally. Real PvE sequences and the unresolved
canonical identity cases are deferred for local verification.
