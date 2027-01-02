# Genius Invokation Logger - one-sided stream prototype

Version 1.0.0rc1 is a screen-only logger for uninterrupted Genius Invokation TCG
matches. It reads frames through FFmpeg; it does not inspect game memory,
inject code, or control the game.

Implemented now:

- automatic match start/end detection with temporal debounce;
- local recordings and any direct live-media source supported by FFmpeg;
- letterbox removal and automatic calibration of common centered crops;
- incremental NDJSON journal while the source is running;
- one sealed `*.gil.json` file per detected match;
- phase screens, own starting-hand choices/fingerprints, own dice and rerolls,
  one-second action-field dice snapshots, and own victory result on the
  supplied English 1920x888 fixture;
- context-aware round counting and separate `Battle X/Y` state;
- language-independent numeric counter recognition: only fixed-position `X/Y`
  glyphs are read, never the localized word beside them;
- integrity verification and explicit detector-confidence/evidence fields.
- portable proof packages with `report.html`, key redacted frames, a copy of
  the sealed log, and a hash manifest.
- locale-independent field-character fingerprints and optional catalog-backed
  English identities, reset independently for each battle;
- temporally deduplicated large-card presentations on both board sides, with
  resolution followups and unresolved candidates retained instead of guessed
  card plays;
- stable local Action Hand snapshots with catalog-backed identities, detected
  draws, elemental tuning, and explicitly unresolved unexplained removals;
- session summaries with analyzed-frame/media/elapsed counts, effective FPS,
  processing realtime factor, peak RSS, and pinned catalog provenance.
- Replay v4 character HP, energy, active-slot and positive aura observations
  on supported layouts, plus passive field tracking and optional calibrated
  item, panel, complete-aura and combat-indicator profiles.

See [roadmap implementation and validation](docs/roadmap-completion.md) for
coverage, measured limitations and outstanding real-match acceptance.
See [observation traces and visual recognition](docs/trace-and-visual-roadmap.md)
for trace options, compatibility and the current validation plan.
The [offline Ollama experiment](docs/ollama-vlm-probe.md) describes bounded
frame-routing tests on local recordings.

`card_played` is automatic only when the presentation and a unique catalog
visual identity are both confirmed. Without a visual index, the same frame is
stored as `observation_unresolved` with its fingerprint and candidates. Combat
indicators require a reviewed calibration and do not apply inferred HP deltas.
Generic discards and causal effect reconstruction remain unresolved. Replay v4
requires every confirmed card's catalog-derived English name, `card_type`, and
`card_subtypes`; the log never guesses them from localized card text.

## Local catalog

The source checkout uses `catalog/local-snapshot/snapshot.catalog.json` and
its visual index by default. Gaja can read the same catalog through
`gil_replay.local_catalog`. The snapshot has an unknown game version.
Set `GIL_LOCAL_CATALOG_DIR` to use a different copy of that snapshot.
Use `--catalog` with a separately built GIL manifest to select another catalog
for a logging run. The local snapshot and artwork are excluded from wheels.

## Requirements

- Python 3.11, 3.12 or 3.13
- `ffmpeg` and `ffprobe` on `PATH`
- optional `tesseract` on `PATH` to supplement image-only `1/2` and `2/2`
  battle-counter recognition

Install the package in a virtual environment:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
```

On Windows PowerShell, activation is `.venv\Scripts\Activate.ps1`.

## Real-time logger

Use a direct stream/media URL:

```bash
gil-logger stream "https://host/path/direct-stream.m3u8" \
  --out artifacts/live-session --observer-id player
```

On Windows, live desktop capture is supported directly with FFmpeg's `gdigrab`:

```bash
gil-logger stream desktop --out artifacts/live-session --observer-id player
```

Or test the same capture loop on a recording:

```bash
gil-logger stream /path/to/game.mkv \
  --out artifacts/test-session --observer-id player
```

Add `--realtime` only when a local file should be throttled to its original
wall-clock speed. Direct web-page URLs are not resolved; pass an FFmpeg-readable
media manifest, RTMP/SRT source, capture-device source, or local recording.

Supported release platforms are 64-bit Windows 10/11 and current 64-bit Linux
distributions with Python 3.11, 3.12, or 3.13 and FFmpeg 6 or newer. Other
platforms may work but are not release-gated.

The output directory receives:

- `<session>.ndjson` - append-only records written during recognition;
- `<session>-match-0001.gil.json` - finalized one-sided match log;
- `<session>-match-0001.proof/report.html` plus `frames/` and `manifest.json` -
  portable key-moment evidence retained directly from the live decoder;
- `<session>.summary.json` - list of detected matches.

Proof capture is enabled by default and does not retain the complete live video.
The manifest instead records a digest of the decoded frames processed during
the detected match and hashes every retained proof frame. Use
`--no-proof-report` only when no screenshots may be written.

Default boundary logic is intentionally based on uninterrupted matches:

- field present for 1 second -> start;
- field absent for 4 seconds -> end;
- `Victory` -> immediate end;
- non-card gameplay between matches remains `OUTSIDE` and is ignored.

The four-second exit delay absorbs full-screen TCG animations found in the
sample. Tune it with `--enter-ms`, `--exit-ms`, `--enter-score`, and
`--exit-score` only after collecting a failing fixture.

Within a match, `Reroll` starts a new round only after setup/end phase. The same
screen during Action Phase is logged as `action_effect` and does not increment
the round. Battle transitions are independent: `Battle 1/2 -> 2/2` may occur
inside an already active round.

## Cropped sources

Common centered crops are calibrated from a recognized phase screen and mapped
back to canonical UI coordinates. The sample also passes after a centered crop
from 1920x888 to 1440x800. A region removed by the crop cannot be logged: for
example, cutting off the bottom edge removes the `End Phase` indicator. Keep HP,
cards, counters and dice visible if future detectors must read them.

## Offline tools

`auto-log` processes one known recording without real-time session splitting;
`inspect` creates a broad diagnostic report; `proof-report` creates a compact
audit package from semantic evidence links; `verify` checks a finished log;
`proof-verify` checks every package file and optionally the original video;
`catalog-check` validates an external versioned card-data manifest.
`catalog-import` converts current-version English TCG data into a pinned local
`*.catalog.json`. The recommended public metadata source is
[`theBowja/genshin-db`](https://github.com/theBowja/genshin-db), which provides
English action-card, character-card, and embedded skill records with stable
numeric IDs. Normal logging does not take a game-version CLI option: the
catalog revision in the log is the authority.

```bash
gil-logger auto-log /path/to/game.mkv --out artifacts/match.gil.json
gil-logger verify artifacts/match.gil.json
gil-logger proof-report artifacts/match.gil.json \
  --video /path/to/game.mkv --out artifacts/match-proof
gil-logger proof-verify artifacts/match-proof --video /path/to/game.mkv
gil-logger catalog-check catalog/example.catalog.json
gil-logger evaluate /path/to/annotations.json /path/to/bundles --sources /path/to/videos
```

For interrupted sessions recorded by the current version, recover the complete
journal records without inventing a match result:

```bash
gil-logger journal-recover artifacts/session.ndjson --out artifacts/recovery.json
```

The recovery report distinguishes completed bundles from incomplete, unsealed
prefixes. A torn final line is discarded and reported; corruption in any
complete line is an error. Older journals without full headers and observations
cannot be replayed. Recovery does not recreate proof screenshots.

The proof directory contains `report.html`, `frames/*.jpg`, `match.gil.json`,
and `manifest.json`. Open `report.html` directly; it has no network or server
dependency. Keep or transfer the directory as one unit. By default player-name,
UID and other edge regions are blacked out. `--no-redact` is an explicit opt-out.

The manifest records SHA-256 for the source video, HTML, copied log and every
frame. Therefore the original video may be removed after generation while the
selected visual evidence remains reviewable. Hashes expose later file changes;
without an external signature they do not establish who created the recording.
For a report built afterward from a supplied recording, hashes and timestamp
links do not prove that the recording originally produced the log. Inspect
the evidence itself before drawing conclusions. Fixed frame masks are not a
guarantee of anonymity; inspect screenshots before sharing. The copied log and
HTML may contain private hand identities and other private observations even
when all screenshots are masked. Treat the entire proof package as private;
there is no public-redacted export format.

Catalog synchronization uses a persistent kernel-backed lock file
(`*.lock.v2`). Its existence does not mean synchronization is in progress.
Do not delete it while any logger is running. Stop older logger versions
before upgrading; the old PID-file lock protocol cannot coordinate with the
new protocol.

Visual indexes with a declared SHA-256 are verified against the bytes actually
loaded, and array shapes, types, counts and catalog identities are checked.
Legacy local snapshots without a digest warn rather than being treated as
hash-verified. Rebuild them with `tools/build_local_snapshot.py`.

## Recognition benchmark

Keep recordings, annotations, policies and generated output outside the
repository unless separately reviewed for redistribution. Each fixture in a
version 1 annotation dataset represents exactly one recorded match:

```json
{
  "schema_version": 1,
  "dataset_id": "local-validation",
  "fixtures": [{
    "id": "recording-01",
    "source": {"file": "recording-01.mkv", "sha256": "<actual SHA-256>"},
    "expected": {
      "round_count": 1,
      "scored_kinds": ["round_started", "card_played"],
      "events": [{"kind": "round_started", "at_ms": 10000,
                  "tolerance_ms": 750, "payload": {"round": 1}}]
    }
  }]
}
```

Replace the example values with independently reviewed annotations. Declare
only event kinds exhaustively labeled throughout the fixture; including a
kind with no expected events measures false positives. Unlisted kinds are
not scored. Optional event fields are `actor`, a payload subset and
`identity` (an English name or a hand-slot list; null means unscored).
Optional `final_battle` checks a subset of final battle state.

```bash
gil-logger benchmark /path/to/annotations.json \
  --sources /path/to/videos --catalog /path/to/snapshot.catalog.json \
  --out artifacts/benchmark-run --policy /path/to/acceptance.json
```

The command requires a new output directory, checks pinned recording hashes,
runs the same recognition pipeline as auto-log, verifies each log, and writes
`report.json`, normalized annotations and the generated bundles. The report
contains input hashes, runtime configuration, precision, recall, exact-name
accuracy and unresolved rate by detector and fixture. It does not establish
recognition accuracy without real independently annotated recordings.

An optional policy has `schema_version: 1` and a `targets` object keyed by
`overall` or detector name (e.g. `battle`, `roster`, `hand`, `played_card`).
Each target can set `min_precision`, `min_recall`, `min_exact_name_accuracy`,
`max_unresolved_rate`, `min_expected_events` or `min_identity_expected`.
Use positive sample minima and agreed thresholds; an absent detector or
undefined required metric fails. Integrity and final-state checks always
gate acceptance. Without a policy, all annotated expectations must match.
The command exits nonzero on a failed gate.

## Spatial evidence

Pass `--spatial-log` to `gil-logger stream` to write a separate
`SESSION.spatial.ndjson` alongside the normal journal. The session summary
contains its path. Each frame has an `at_ms`/ `frame_id`, original image
size, source crop, zoom and element records. `source_box` uses original
frame pixels in half-open `[left, top, right, bottom]` format. Element IDs
are local to a frame. Observation links use the match ID and observation ID.
Event links use the match ID, event sequence and the event's evidence IDs.
Links without an exact timestamp or spatial evidence remain empty or null.

`basis` distinguishes calibrated controls, detector sample regions and
detected vertical card edges. The latter still use the sampled vertical
extent. These boxes do not establish that a tap is safe or that an item is
fully visible. Unknown elements are omitted. The sidecar is local diagnostic
data and is not covered by the replay seal.

For a live calibrated 772×360 phone field, `observe_field(...,
include_spatial=True)` returns the same coordinate format for recognized
dice, roster entries and supports or summons. Its boxes describe calibrated
slots or sample areas. Other layouts and unrecognized objects remain unknown.
Navigation controls are available from `encounter_ui.observe` with the
`controls` section. Input ownership remains with the caller.

On the local 12-second fixture montage, two alternating runs took 4.59–4.99 s
without spatial logging and 5.13–5.33 s with it. These offline timings are
illustrative. Measure live latency on the target device before enabling
per-frame logging during a timed match.

## Runtime benchmark

Use a local uninterrupted or multi-match recording with an independently
checked match count and SHA-256. Run separate measurements with and without
proof generation:

```bash
gil-logger benchmark-runtime /path/to/recording.mkv \
  --source-sha256 ACTUAL_SHA256 --expected-matches 2 \
  --catalog /path/to/snapshot.catalog.json \
  --repeats 3 --analysis-fps 4 --proof \
  --out artifacts/runtime-run --policy /path/to/runtime-policy.json
```

Each repeat launches a new Python logger process, uses the same pinned inputs
and runs without real-time throttling. The report includes every repeat and
min/median/max, analyzed frames, media and elapsed seconds, processing FPS,
real-time factor, Python process peak RSS and CPU time, retained output bytes,
and input/environment provenance. FFmpeg child memory and CPU are not included
in the Python resource metrics. Use a separate OS-level measurement for total
process-tree resource consumption.

An optional JSON policy uses schema version 1, for example:

```json
{"schema_version": 1, "limits": {
  "min_processing_realtime_factor": 1.0,
  "min_media_seconds": 600,
  "max_peak_rss_bytes": 1073741824
}}
```

These are illustrative thresholds, not validated release requirements.
Additional supported limits: `min_effective_processing_fps`,
`max_elapsed_seconds`, `max_cpu_seconds`, `max_output_bytes`. Every repeat
must pass each supplied limit, reach EOF, analyze frames, produce the expected
match count and verify all generated logs and requested proof packages.
Missing required measurements fail. A failing run still produces a report
and the command returns a nonzero exit code. Keep reports and diagnostic
worker logs private; they may include local filenames. Run on the target
hardware with a long recording to measure sustained performance. This
offline runner is not a live-capture latency test.

The distribution CI job installs FFmpeg and runs a real-decoder smoke test
on generated non-game video, including repeated subprocess runs. This checks
execution and measurement plumbing, not gameplay accuracy or sustained
performance. For empirical validation, independently annotate recordings
covering ordinary matches, mid-match starts, closely spaced card plays,
ambiguous effects, and multi-match sessions. Run recognition and runtime
benchmarks against those pinned inputs on the target hardware, with and
without proofs, and retain the reports locally. Do not infer acceptance
thresholds from the synthetic smoke test.

The runtime match count includes recordings that started and were saved.
An input ending or an interruption produces an incomplete replay with a
`recording_ended` event and an `incomplete` phase. It does not establish
a match result. An observed result screen or a debounced absence of the TCG
field ends the match. The latter is an inferred boundary and may lack a winner.
Journal recovery distinguishes a sealed incomplete recording from an unsealed
prefix.

### Local CPU profiling

On Windows, Python 3.12, an 8-logical-CPU Intel machine, a 12-second
772×360 montage of existing test fixtures decoded at 4 FPS took 23.45 s
median before the crop optimization and 4.61 s median afterward at
4 analysis FPS, with three runs each. The optimized proof-enabled median
was 5.79 s. These are offline measurements, excluding FFmpeg resource usage
from Python RSS and CPU figures. The montage is not an annotated match.
In a separate single-run comparison, 1, 2 and 4 analysis FPS took 2.64,
4.03 and 7.02 s respectively. The 1 FPS run missed all five dice-pool observations
seen at 4 FPS, and the 2 FPS run produced four. Keep the 4 FPS default
until annotated recordings establish an acceptable accuracy trade-off.

For 972 fixture crops, OpenCV grayscale conversion followed by the existing
Pillow bilinear resize reduced descriptor time by approximately 4.2×.
No tested template threshold crossings were observed. This does not establish
gameplay accuracy. The profiling machine reported zero CUDA devices.
GPU or local-model inference remains a future experiment requiring an
end-to-end comparison on annotated data and the target hardware.

## Portable replay and proof contracts

Replay v4 and proof v2 are the only supported replay and proof contracts.
Older replay/proof versions are rejected. Reprocess original recordings;
relabeling old outputs would turn bookkeeping assumptions into false observations.
JSON Schema envelopes and an original synthetic replay with a fixed seal are
available under `src/gil_replay/contracts/` in the checkout and under
`gil_replay/contracts/` in installed distributions.

- `replay-v4.schema.json`: nullable observational state with RFC 8785 sealing.
- `proof-v2.schema.json`: relative paths, hashes and evidence links.
- `synthetic-v4.gil.json`: non-game example, including unknown battle total
  and a Unicode observation, requiring no external assets.

Event and observation sequence numbers are zero-based in their respective
arrays. Replay in event sequence order, not timestamp order; delayed recognition
may emit an earlier timestamp. Observation IDs are local to a bundle and
referenced by event evidence. `null` represents unknown values, not zero;
unrecognized or unobserved game state must not be inferred as fact. Private
events describe the observer's visible information, not a share-safe export.
Consumers should reject unsupported major schema versions, tolerate additional
metadata fields and preserve unknown payloads rather than assigning new meanings.

Replay and proof seals hash RFC 8785 canonical UTF-8 JSON with the top-level
seal omitted. The included synthetic fixture provides a conformance vector.
Catalog schemas and catalog-record hashes are independent of replay versions.

```bash
gil-logger stream /path/to/video.mkv --out artifacts/v4
gil-logger auto-log /path/to/video.mkv --out artifacts/v4.gil.json
```

V4 initially leaves hand and deck counts, dice total, HP, maximum HP,
energy, maximum energy, defeat status, active character, phase and battle
index unknown. The three reference slots are possible UI positions, not
confirmed characters. Empty observation collections are not claims that
the full game collection is empty. Round numbers count recorded round
transitions and do not assert the absolute round in a mid-match capture.
An observed count establishes a baseline; relative events cannot create
one. Unobserved round draws invalidate hand/deck counts rather than
generating assumed draw events. An observed round also invalidates the
previous dice pool until new evidence arrives. Absolute
`character_state_observed` and `player_counts_observed` events are
available for external/manual sources; no new automated HP/energy or
deck-count detector is claimed. Ambiguous card presentations retain the
existing conservative policy.

An independent consumer example reads the replay or a moved proof directory
without importing the logger. Install `rfc8785` to verify seals.
Proof packages remain private by design:

```bash
python -I tools/read_replay.py src/gil_replay/contracts/synthetic-v4.gil.json
python -I tools/read_replay.py /path/to/match.proof
```

Stream exits with status 2 when one or more requested proof packages fail
while replay logs were saved. The session summary lists these failures.
Offline proof generation requires a new destination and stages its package
before publishing. `verify --catalog PATH` additionally checks card-play
identity fields and record hashes against the supplied catalog.

New replay output refuses to replace an existing match file. Use a new match
ID or output path; no-clobber atomic publication requires hard-link support
on the destination filesystem. The logger does not silently overwrite an
existing proof package.

Distinct presentation actors and resolved identities split temporal episodes.
The existing card resolution window still abstains on closely spaced
presentations, which may include legitimate new plays. Its precision/recall
trade-off requires annotated fast-play and effect-resolution recordings before
it can be tuned safely.

Live URL and desktop capture default to a 30-second decoded-frame
inactivity timeout. Set `--inactivity-timeout SECONDS` for a different
limit, or 0 to disable it. Local files have no default inactivity timeout.
A stalled decoder is stopped; the active match remains a recoverable journal
prefix rather than a fabricated completed match. Automatic reconnection is
not supported because it would require explicit discontinuity semantics.

Native verification accepts only replay v4 and validates
record metadata before replay. It rejects unknown versions, duplicate evidence
references, negative timestamps, invalid confidence, backwards rounds and
events after match end. Delayed event timestamps remain permitted.

JSON Schema validates structure, not semantic replay or authenticity. The
example checks seals, file hashes and basic references only; use
`gil-logger verify` and `gil-logger proof-verify` for full native verification.
Proof paths are package-relative, and the directory must be transferred intact.
No external consumer or game integration is certified by these tests.

## Asset provenance and publication

`ASSET_PROVENANCE.json` inventories tracked runtime recognition assets,
test fixtures, and identified embedded image references, with pinned Git
blob IDs and separate redistribution and privacy review status. No
unreviewed entry is represented as licensed for redistribution.
Prototype CI checks inventory coverage and identity; it does not grant rights.

Before publishing a repository or distribution containing these assets,
establish the original capture/source, obtain or document the rights basis,
inspect the visual content for private information, and record the evidence
and review decisions for each entry. Remove or replace assets that cannot
be cleared. The release preflight is:

```bash
python tools/check_assets.py --require-approved
```

Run the runtime dependency audit with `--release` against the pinned
requirements file produced by the validation workflow. This blocks all
advisories, including prototype exceptions.

The external catalog cache, private recordings, and generated proof
packages remain outside release artifacts. The inventory covers tracked
asset files and the identified embedded reference source; it is not a
substitute for inspecting source code for further embedded third-party data.

## Validation gates

The GitHub Actions validation workflow runs the existing cross-platform
tests and distribution checks, plus blocking Ruff, mypy and pip-audit
checks. Superseded runs for the same ref are cancelled automatically.
No lint rule or type-check diagnostic is globally disabled to bypass a
failure. The dependency audit scans the exact resolved runtime dependency
versions (including transitive dependencies) in an isolated Linux/Python
3.11 environment, excluding the unpublished GIL distribution itself.
Advisory service outages, incomplete audits and vulnerabilities fail the
prototype audit, except for the explicitly accepted unfixed advisory
CVE-2026-137940 affecting Pillow 13.0.0. It is reported as a CI warning,
not hidden. The exception applies only to that package, version and advisory
and automatically stops applying when the audit lists a fixed version.
Pillow requires at least 13.0.0 for the earlier security fixes. Stable release
approval still requires a strict audit without prototype exceptions.
This does not certify every possible dependency resolution, FFmpeg build,
operating system, or private catalog.

For local code checks with the development extra installed:

```bash
python -m ruff check src tests tools
python -m mypy src/gil_replay
```

Match-local battle counter, field dice and hand sampling stability are
handled by independent temporal trackers in `gil_replay.trackers`.
The recorder remains responsible for observations, event emission and
output publication. Thresholds and conservative identity policies have
not changed.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Recorded-frame identity tests requiring the external local catalog report a
skip when their reference files are absent. Set `GIL_LOCAL_CATALOG_DIR` to a
provisioned snapshot and `GIL_REQUIRE_CATALOG_TESTS=1` to treat missing catalog
integration data as a test failure. Use `GIL_CATALOG_OFFLINE=1` to disable
catalog downloads and npm freshness checks. Geometry-only and synthetic
catalog tests do not need the private snapshot.

The package does not contain the source recording or generated reports.
Evaluation requires a separately supplied annotation dataset and its matching
bundles. To build and smoke-test a standalone distribution:

```bash
python -m pip install -e ".[dev]"
python -m build
python -m twine check dist/*
python tools/check_distribution.py dist
```

The distribution check installs the wheel in an isolated virtual environment
using the current environment's installed runtime dependencies, runs both
console entry points outside the source tree, and checks that runtime assets
are packaged while local snapshots and generated output are excluded. The
build check does not authorize redistribution of game-derived assets.

The project code is distributed under the MIT License in `LICENSE`; dependency
and game trademark notices are in `THIRD_PARTY_NOTICES.md`. Downloaded catalogs
and artwork remain external user cache data and are not included in release
artifacts. Tracked screen-recognition templates still require a provenance
and redistribution review before publication.
