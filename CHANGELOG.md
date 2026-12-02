# Changelog

All notable architectural milestones and measured benchmarks for `forecast-regime-guard`.

## [1.0.0] - 2026-12-02
### Added
- Committed visual evidence pipeline (`tools/generate_evidence.py`) generating `docs/banner.svg`, light-background `docs/architecture.svg`, two labeled matplotlib charts, 1280x640 OpenGraph card (`assets/social-preview.png`), terminal replay (`docs/video/demo.gif`, `docs/video/demo.mp4`, `docs/video/manifest.json`), and zero-CDN GitHub Pages explorer (`docs/index.html`).
- Three Architecture Decision Records (`ADR-001` through `ADR-003`) covering rolling-origin causality, the observed-sales censorship paradox, and the offline simulator boundary.
- Full `README.md` with all 21 published metrics guarded directly by anchored phrases in `tools/check_numbers.py`.

## [0.3.0] - 2026-12-02
### Added
- `tools/collect_metrics.py`, `tools/check_numbers.py`, and `tools/check_repo_hygiene.py`.
- Cross-version Python 3.11, 3.12, and 3.13 GitHub Actions CI matrix verifying hygiene, AST lint, 72 tests at 100.0% line coverage, and committed receipts.

## [0.2.0] - 2026-12-02
### Added
- 72 property-named unit tests reaching 100.0% line coverage via zero-dependency `tools/run_tests.py`.
- Three deterministic experiments (`exp1` through `exp3`) measuring leakage understatement, regime-sliced WMAPE, and stockout severity sweeps.

## [0.1.0] - 2026-12-02
### Added
- 36-month multi-SKU demand & stockout simulator (24 SKUs x 156 weeks = 3,744 rows), pure-stdlib Gaussian-elimination Ridge forecaster, causal stockout imputer, SQLite regime views, validation-before-import adapters for XGBoost and Prophet, and CLI gate checks.
