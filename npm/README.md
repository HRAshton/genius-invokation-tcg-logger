# npm catalog source

The package is pinned in `package.json` and `package-lock.json`. The generated
catalog and `node_modules` are ignored by Git. Node is needed for building, and
Python reads the resulting snapshot without Node.

From the repository root, install the pinned dependency with
`npm ci --prefix logger/npm --ignore-scripts`. If the snapshot is absent, build
it with `python logger/tools/bootstrap_npm_snapshot.py --package logger/npm/node_modules/@gi-tcg/static-data --out logger/catalog/local-snapshot`.
This explicit bootstrap downloads reference artwork from Piovium. The npm package
provides metadata and asset names. It does not contain the image files.

GIL checks the npm registry when opening the default catalog and warns if the
published version is newer. A failed check leaves the local snapshot usable.
Set `GIL_CATALOG_OFFLINE=1` or `GIL_CATALOG_NPM_CHECK=0` to skip the check.
The check does not install packages or modify the snapshot.

To update, review and update the npm dependency and lockfile, then run
`npm ci --prefix logger/npm --ignore-scripts`. To reuse existing artwork when
the entity IDs and asset names still match, run
`python logger/tools/build_npm_snapshot.py`. It refuses changed entities or
assets. For new artwork, bootstrap into a new directory, validate it, and point
`GIL_LOCAL_CATALOG_DIR` at that directory. Keep the previous snapshot until
validation is complete.

The package version does not establish the game version or controller support.
Review game rules and test recognition against saved frames after an update.
