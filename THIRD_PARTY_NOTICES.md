# Third-party notices

Runtime dependencies are not vendored. Installed versions retain their own
licenses:

- NumPy — BSD-3-Clause;
- Pillow — HPND;
- SciPy — BSD-3-Clause;
- OpenCV (opencv-python-headless) — Apache-2.0 for OpenCV; wheel components retain their respective licenses;
- rfc8785.py (Trail of Bits) — Apache-2.0;
- FFmpeg — LGPL/GPL components according to the user's FFmpeg build.

The logger can download English Genius Invokation TCG metadata and artwork
from the Piovium static-data API. That external data is cached outside the
package and is not redistributed in release artifacts.

Genshin Impact, Genius Invokation TCG, and related artwork and trademarks are
property of their respective owners. This project is an unaffiliated
interoperability tool. Its small UI templates are used only for screen-layout
recognition.

The phone UI templates were extracted from the local Gaja calibration fixtures.
Their game artwork and UI remain the property of their respective owners.
The source checkout contains a separate local catalog snapshot under
`catalog/local-snapshot`. Its artwork and metadata retain their respective
owners' rights. The snapshot is excluded from Python distribution artifacts.
Catalog versions and provenance must accompany any external reference set.

See `ASSET_PROVENANCE.json` for tracked file identities, known group-level
provenance and outstanding redistribution/privacy reviews. Inclusion in this
inventory or successful prototype CI is not permission to publish an asset.
