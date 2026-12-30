# Batch 1 implementation checklist

See [the branch review](roadmap-review.md) for current local verification,
the confirmed-row fix, and the remaining visual acceptance requirements.

This is an engineering estimate, not accuracy or completion of acceptance.
The original seven detector groups use four equally weighted items each;
CH-05 (Replay integration) and quality gates are tracked separately.
The earlier reported 19/28 was an arithmetic error: the listed checks
totaled 18/28. The new opponent-turn path adds one partial item, not a
verified completion.

**Current estimate:** 18 implemented in the supported layout / 28 (64%);
28/28 have some implementation work; 25/28 (89%) have a prepared
implementation package under the user's revised workflow: 18 in the
original supported scope and seven prepared packages (UI-01c/d, UI-02d,
UI-03d, CH-02d, CH-03c/d). Three aura items remain partial. The PvE
package provides provisional visual track IDs, not canonical character
identity across gaps. Visual acceptance
remains separate. No synthetic fixture counts as a real recording.
Partial does not mean the visual requirement is fulfilled. Implementation
work proceeds sequentially without waiting for local recordings or CI;
those acceptance checks remain explicitly deferred. A green CI
does not establish full-match accuracy.

| ID | Subtask | Status |
| --- | --- | --- |
| UI-01a | Button shape/color recognition | Implemented |
| UI-01b | Active/inactive appearance of two reviewed skill buttons | Implemented |
| UI-01c | Remaining skill-button positions and states | Implementation prepared; CI #41 passed; real active third examples deferred to local validation |
| UI-01d | Switch/confirm/end-turn button states | Implementation prepared: matched selection/switch confirmation and end-round prompt appearance; dim/unknown distinction; real switch/end/disabled examples and EN templates deferred |
| UI-02a | Main match phases | Implemented |
| UI-02b | Text-independent visual phase cues | Implemented in supported layouts |
| UI-02c | Gold/blue turn hints | Implemented |
| UI-02d | Transition-phase classification | Implementation prepared: turn-announcement hints separate from current turn; muted phase/selection context and unknown fallback; real localization matrix deferred |
| UI-03a | HP digits | Implemented |
| UI-03b | Energy pips | Implemented |
| UI-03c | Round and dice counters | Implemented in existing scope |
| UI-03d | Resolution/localization validation | Implementation prepared: repeatable annotated EN/RU numeric matrix at native, scaled and letterboxed sizes; report execution and real desktop matrix deferred |
| CH-01a | Local HP in calibrated three-slot layout | Implemented |
| CH-01b | Opponent HP in calibrated three-slot layout | Implemented |
| CH-01c | Local catalog-bound energy | Implemented |
| CH-01d | Opponent catalog-bound energy | Implemented |
| CH-02a | Local active slot | Implemented |
| CH-02b | Opponent active slot | Implemented |
| CH-02c | Confirmed switches and stable slot binding | Implemented |
| CH-02d | Continuous observation during opponent turn | Implementation prepared: stable blue/dim field, independent row validation and per-fact continuity; real settled-opponent recordings deferred |
| CH-03a | Observed defeat | Implemented |
| CH-03b | Preserve known values across unknown frames | Implemented |
| CH-03c | Real revival sequence | Implementation prepared: confirmed stable-slot zero-to-positive HP transition with explicit evidence; synthetic both-side regressions; real sequence deferred |
| CH-03d | Other PvE slot configurations | Implementation package prepared: variable 1/2/3/4 rows and adjacent unique portrait track IDs in Replay evidence; real calibration and canonical identity across gaps deferred |
| CH-04a | Positive elemental icon evidence | Implemented |
| CH-04b | Multiple simultaneous auras / complete sets | Partial: typed full-set reconciliation; visual detector missing |
| CH-04c | Confirmed aura removal | Partial: confirmed empty/subset state supported; visual absence evidence missing |
| CH-04d | Reapplication of same aura | Partial: confirmed removal/reappearance sequence supported; real sequence missing |

## UI-01c: implementation prepared

Acceptance checklist for the calibrated 772x360 reference layout:

- [x] Read both three- and four-button row geometry.
- [x] Recorded dim third/fourth controls and mixed active/dim rows.
- [x] Inspect real charged fourth button; calibrate glow-aware recognition.
- [x] Prevent left mask from shifting the row indices; retain known
  positions when only the rightmost button is unreadable.
- [x] Add real-fixture and synthetic position/masking regression tests.
- [x] UI-01c regression tests and CI #41 passed at 2700b22.
- [ ] Real active rightmost button on a three-button row and real active
  third (extra skill) on a four-button row. Synthetic crop relocation
  does not substitute for these samples.

The user requested proceeding without waiting for local validation.
UI-01c implementation is prepared; its remaining real fixture check is
deferred. It is not counted as fully empirically verified.

## UI-01d: implementation prepared

- [x] Reuse positive selection context and existing switch target checks.
- [x] Separate matched template shape from bright/dim appearance.
- [x] Observe end-round prompt without implying a completed end action.
- [x] Preserve unknown brightness and ambiguous switch targets.
- [x] Add regression tests using existing assets and synthetic variants.
- [x] UI-01d CI #42 passed at 83710b2; local empirical checks deferred.
- [ ] Real inactive confirm, switch prompt and end-round sequences; EN
  switch/end templates or a verified text-independent substitute.

Switch and end use existing localized Russian labels as context, not
language-independent recognition. The dim ratio is a synthetic candidate.
No clickability or actual game action is inferred.

## UI-02d: implementation prepared

- [x] Classify reviewed gold/blue turn announcements independently of the
  current hourglass (which may still describe the previous turn).
- [x] Require positive phase/selection context for muted bands; retain
  unknown on conflicting or missing context.
- [x] Expose structured visual hints in FrameAnalysis and spatial logs.
- [x] Keep Replay phase/priority authority unchanged and continue blocking
  character updates during visible bands and non-action phase labels.
- [x] Add recorded-frame and synthetic conflict/spatial regression tests.
- [ ] Current CI and real EN/RU transition matrix, including end-phase
  and selection examples; no exact phase inferred from color alone.

## UI-03d: implementation prepared

- [x] Label existing EN/RU reference frames with visible numeric values.
- [x] Prepare native, two resized and two letterbox profiles.
- [x] Report each expected field as correct, wrong or missing; distinguish
  unlabelled outputs from false positives.
- [x] Add offline report CLI and metric/geometry regression tests.
- [ ] Run the report and inspect mismatches locally; real desktop and
  additional resolution/localization captures remain deferred.

Run: `PYTHONPATH=src python -m gil_replay.numeric_validation --output build/numeric-validation.json`.
The 20 cases are transformations of four existing frames, not 20
independent matches. This report does not measure full-match accuracy.

## CH-02d: implementation prepared

- [x] Require observed blue/dim controls and adjacent stable field samples.
- [x] Reject known transition/selection/card/skill overlays and missing UI.
- [x] Validate complete HP/active geometry independently for each side;
  missing or ambiguous readings on one side cannot erase the other.
- [x] Confirm each fact across adjacent samples; a missing side breaks only
  its own confirmation. Unbound PvE rows remain observations, not IDs.
- [x] Add synthetic row-dropout and temporal regression tests.
- [ ] Real opponent-turn sequences, detection recall and current CI.

This is conservative continuous sampling, not guaranteed coverage of
animations or every frame. The empirical acceptance is deferred.

## CH-03c: implementation prepared

- [x] Require two adjacent positive HP observations after observed zero.
- [x] Mark the existing absolute HP event with observed_revival metadata;
  no new schema version, no healing amount or source inferred.
- [x] Reject conflicting zero/living evidence before temporal consensus
  and suppress energy updates while the slot is confirmed defeated.
- [x] Synthetic sequences on both sides cover unknown frames, long
  gaps, duplicate suppression and unchanged active-slot authority.
- [ ] Current CI and real defeat/revival footage for both sides.

## CH-03d: implementation package prepared

- [x] Preserve visible HP and target on supported variable rows, including
  three-card rows after a variable layout has been seen.
- [x] Sample aligned portrait artwork and associate mutually unique
  adjacent matches with conservative distance and margin thresholds.
- [x] Keep track IDs through changes in count and position when the
  visible match is unique; abstain on duplicates and missing portraits.
- [x] Keep visual tracks in evidence, not fixed character IDs; prevent
  fixed-slot events after entering variable-layout mode until battle reset.
- [x] Add synthetic reorder, gap, duplicate and Replay regression tests.
- [ ] Execute tests and calibrate thresholds with annotated real PvE
  sequences. Identical monsters and identity across visibility gaps
  remain unresolved; no canonical roster assignment is claimed.

Next implementation item: CH-04b.

## Acceptance gates

- [x] CH-05: existing Replay v4 path for confirmed HP, energy, active
  slots and positive aura evidence; no schema changes.
- [x] Passive visual observation only.
- [x] Previous HEAD 24c896f passed Offline validation (run 52729421785).
- [ ] Current HEAD CI and full repository regression checks.
- [ ] Annotated full EN/RU matches, including stable opponent turns.
- [ ] Multiple aura icons, confirmed removal/reapplication, real revival,
  all skill buttons and different resolutions/PvE layouts.

The opponent stability gate is intentionally conservative. It can miss
rapid actions and blue-turn frames without both dim controls. Thresholds
are engineering defaults and must be validated empirically. The tests
include a synthetic composite of existing recorded frames, not a new
real-game recording. No inferred aura removal or reapplication is emitted. The complete-set
contract is covered by synthetic tests only and does not extend visual
coverage.
