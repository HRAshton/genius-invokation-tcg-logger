# Batch 1 implementation checklist

This is an engineering estimate, not accuracy or completion of acceptance.
The original seven detector groups use four equally weighted items each;
CH-05 (Replay integration) and quality gates are tracked separately.
The earlier reported 19/28 was an arithmetic error: the listed checks
totaled 18/28. The new opponent-turn path adds one partial item, not a
verified completion.

**Current estimate:** 18 implemented in the supported layout / 28 (64%);
27/28 (96%) have implementation work (18 implemented and 9 partial).
One item remains open. The strict completion estimate is unchanged;
the new partial items are synthetic reference scaling/letterbox checks
and unbound PvE row observations. Visual calibration and empirical
validation of all supported items remain necessary.
Partial does not mean the visual requirement is fulfilled. Mark an item implemented only in its stated scope. A green CI
does not establish full-match accuracy.

| ID | Subtask | Status |
| --- | --- | --- |
| UI-01a | Button shape/color recognition | Implemented |
| UI-01b | Active/inactive appearance of two reviewed skill buttons | Implemented |
| UI-01c | Remaining skill-button positions and states | Partial: dim third/fourth positions on recorded RU frames; active examples missing |
| UI-01d | Switch/confirm/end-turn button states | Partial: selection-confirm appearance; switch/end and inactive confirm not verified |
| UI-02a | Main match phases | Implemented |
| UI-02b | Text-independent visual phase cues | Implemented in supported layouts |
| UI-02c | Gold/blue turn hints | Implemented |
| UI-02d | Transition-phase classification | Partial: gold/blue/muted central band appearance, no exact phase semantics inferred |
| UI-03a | HP digits | Implemented |
| UI-03b | Energy pips | Implemented |
| UI-03c | Round and dice counters | Implemented in existing scope |
| UI-03d | Resolution/localization validation | Partial: EN/RU reference normalization and synthetic letterbox checks; real desktop/resolution matrix missing |
| CH-01a | Local HP in calibrated three-slot layout | Implemented |
| CH-01b | Opponent HP in calibrated three-slot layout | Implemented |
| CH-01c | Local catalog-bound energy | Implemented |
| CH-01d | Opponent catalog-bound energy | Implemented |
| CH-02a | Local active slot | Implemented |
| CH-02b | Opponent active slot | Implemented |
| CH-02c | Confirmed switches and stable slot binding | Implemented |
| CH-02d | Continuous observation during opponent turn | Candidate: stability gate; real sequence required |
| CH-03a | Observed defeat | Implemented |
| CH-03b | Preserve known values across unknown frames | Implemented |
| CH-03c | Real revival sequence | Open |
| CH-03d | Other PvE slot configurations | Partial: 1/2/4-card unbound HP/target observations; persistent identity mapping missing |
| CH-04a | Positive elemental icon evidence | Implemented |
| CH-04b | Multiple simultaneous auras / complete sets | Partial: typed full-set reconciliation; visual detector missing |
| CH-04c | Confirmed aura removal | Partial: confirmed empty/subset state supported; visual absence evidence missing |
| CH-04d | Reapplication of same aura | Partial: confirmed removal/reappearance sequence supported; real sequence missing |

## Acceptance gates

- [x] CH-05: existing Replay v4 path for confirmed HP, energy, active
  slots and positive aura evidence; no schema changes.
- [x] Passive visual observation only.
- [x] Last fully green HEAD e7f202c (run 52722211237).
- [ ] Previous HEAD 2c89ab6 failed Ruff SIM300; fix prepared in this increment.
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
