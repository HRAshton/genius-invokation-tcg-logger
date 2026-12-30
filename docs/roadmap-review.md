# Roadmap branch review

For the subsequent implementation and current limitations, see
[roadmap completion](roadmap-completion.md). This review records the earlier
Batch 1 baseline.

Reviewed `feat/roadmap-tracking` at `c37a372` against the supplied GIL
development requirements. The branch contains a substantial Batch 1
implementation and synthetic coverage. The checklist is an engineering
estimate, and does not establish real-game accuracy or completion of Batch 1.
Later batches remain out of scope until the first batch is validated.

## Findings and changes

- A single unconfirmed variable opponent row previously switched the
  recorder into variable-layout mode for the rest of the battle. The mode
  now changes only after adjacent row confirmation. Fixed-slot facts and
  roster data are still withheld on the ambiguous frame itself.
- Multiple positive aura icons for the same slot previously cancelled
  each other in the temporal tracker. They now confirm independently in
  deterministic order. They remain positive-only evidence and cannot
  establish a complete set or an aura removal.
- Corrected static-check issues in numeric type narrowing and replaced
  deprecated Ruff type checks. No quality gates were disabled.

## Requirement coverage and limitations

The Batch 1 checklist tracks UI-01–03 and CH-01–05. The implementation
preserves passive input, separates observations from Replay v4 state, and
retains uncertainty for unsupported layouts. Variable PvE portrait tracks
are provisional visual associations, not canonical character identities.
CH-04b–d remain partial. Complete-set reconciliation is covered by synthetic
tests, but the current visual adapter does not establish full-strip absence,
removal or reapplication. No such evidence is inferred from missing icons.
Localized controls, opponent-turn sampling, revival and variable layouts
still require annotated real recordings.

## Local verification

Windows, Python 3.12, offline catalog mode
(`GIL_CATALOG_OFFLINE=1`, `GIL_CATALOG_NPM_CHECK=0`)

- `python -B -m unittest discover -s tests -q` passed 381 tests.
- `python -m ruff check src tests tools` passed.
- `python -m mypy src/gil_replay` passed on 57 source files.
- `python -m pip check` and `python tools/check_assets.py` passed.
  The asset inventory flags 194 entries for rights or privacy review.
- Isolated `python -m build`, `python -m twine check`, and
  `python tools/check_distribution.py` passed, including installation and
  checks of 96 runtime assets and both entry points.
- The isolated runtime dependency audit reported one finding, Pillow
  13.0.0 / CVE-2026-137940, accepted by the existing prototype-only policy.
  Stable release policy still blocks this finding.

The original remote head passed CI in run 52730320034. The reviewed local
commits require a new CI run after publication. No real-game match was run
for this review. Obtain full EN/RU recordings with visible multiple auras,
confirmed removal and reapplication, defeat and revival on both sides,
settled opponent turns, and variable PvE layouts before claiming visual
acceptance. Include source resolution and timestamps where available.
