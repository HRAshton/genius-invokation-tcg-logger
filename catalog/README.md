# External card catalog contract

The checkout's default catalog is generated from the pinned npm package
`@gi-tcg/static-data`. See `logger/npm/README.md` for installation, update,
artwork bootstrap and startup version checks. The generated local snapshot is
ignored by Git. The package contains metadata and asset names. Reference images
are stored separately.

Card data is deliberately not compiled into the logger. A catalog adapter
creates one current-version `*.catalog.json` manifest and stores artwork beside
it. The logger pins `catalog_id`, `game_version`, `revision`, and image hashes
in generated logs. Normal logging has no game-version option.

The Piovium refresh adapter also saves a `*.raw.json` bundle containing the exact
upstream response bytes, their SHA-256 checksums, the endpoint, fetch time and
visual metadata. The associated content-addressed `*.templates.npz` is required
for offline reconstruction. Keep both files together. Old bundles and indexes
remain available when refreshing. The source images themselves are not retained.

Use `gil-logger catalog-refresh --cache-dir <directory>` to fetch a new snapshot
explicitly. Use `gil-logger catalog-adapt-raw <bundle.raw.json> --out <file.catalog.json>`
to rerun the adapter offline. The existing local snapshot predates raw bundles
and cannot be converted back to exact upstream responses. Fetch a new snapshot
to obtain one. The API's `sinceVersion` describes introduction dates, so the
current game version remains unknown unless independently established.

The Piovium adapter lives in `gil_replay.catalog_adapter`. Gaja consumes the
validated normalized catalog through GIL. Updating the external schema may
require changing the adapter, while the raw bundle preserves the input for tests.

Stable numeric game IDs are canonical. Localized names are labels only and must
never be used as identity. An entry can contain:

- `id`, normalized `card_type`, extensible `card_subtypes`, multilingual `names`;
- normalized dice `cost`;
- relative artwork path and SHA-256;
- upstream/raw fields for rules text, tags, skills, effects and availability.

The supported current metadata source is
[`theBowja/genshin-db`](https://github.com/theBowja/genshin-db). Its English
TCG action-card and character-card records include stable numeric IDs and
embedded skill records. `gil-logger catalog-build-current` converts a current
checkout to `catalog/catalog.schema.json` and derives a source digest. The
logger consumes that pinned local output and never queries a service during a
match.

Candidate supplemental upstream adapters include
[`@gi-tcg/data`](https://github.com/piovium/genius-invokation)
for executable card/rules definitions. The archived
[`genshin-tcg-cbir`](https://github.com/jogerj/genshin-tcg-cbir) project is a
useful reference for artwork-based identification and index rebuilding, but it
should not be treated as a current card-data authority. Licenses, revision/tag
and source URLs must be recorded in every generated catalog. Do not download
remote data during a match; build and validate a pinned local catalog
beforehand.

Adding ordinary cards after a game update should require a new catalog and
rebuilt visual index, not changes to the logger. Code changes can still be
necessary when upstream schemas, UI geometry or game mechanics change.

Catalog schema 2 requires one of four primary types: `character`, `event`,
`equipment`, or `support`. Only the latter three may appear in a
`card_played` event. The logger copies the type and subtypes from the catalog,
never from localized OCR, and pins a hash of the normalized catalog record in
the event. Adapters may add new lowercase subtype labels without changing the
logger.

`catalog-check` validates the normalized manifest. `CatalogVisualMatcher`
implements language-independent dHash matching with an ambiguity margin and
returns stable IDs plus English names. The match-action context detector is
still required before a visual card candidate may become `card_played`.
