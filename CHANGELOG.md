# Changelog

## 1.0.0rc1 — 2026-09-11

- Added OCR-free one/two-battle recognition with stable transition debounce.
- Added catalog-backed roster, Starting Hand, Action Hand, played-card, draw,
  and elemental-tuning recognition with conservative unresolved outcomes.
- Added sealed replay logs, live proof packages, source/proof verification,
  and runtime/peak-memory summaries.
- Added Windows desktop capture and centered-crop/letterbox normalization.
- Added a source-pinned golden evaluator with per-video and per-detector
  precision, recall, exact-name accuracy, and unresolved rate.
- Licensed the project code under the MIT License.

The RC intentionally excludes HP/damage/energy, switches, effects, statuses,
summons, and supports from the automatic-accuracy contract.
