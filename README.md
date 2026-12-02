<p align="center">
  <img src="docs/banner.svg" alt="forecast-regime-guard: Rolling-Origin Demand Forecasting Leakage & Censorship Audit" width="100%">
</p>

<p align="center">
  <a href="https://github.com/deepikanaiduv/forecast-regime-guard/actions/workflows/ci.yml"><img src="https://github.com/deepikanaiduv/forecast-regime-guard/actions/workflows/ci.yml/badge.svg" alt="CI Status"></a>
  <a href="https://deepikanaiduv.github.io/forecast-regime-guard/"><img src="https://img.shields.io/badge/Interactive_Explorer-GitHub_Pages-38bdf8" alt="Interactive Explorer"></a>
  <img src="https://img.shields.io/badge/Python-3.11%20|%203.12%20|%203.13-3776ab" alt="Python Versions">
  <img src="https://img.shields.io/badge/Tests-72_passed-22c55e" alt="Tests">
  <img src="https://img.shields.io/badge/Line_Coverage-100.0%25-16a34a" alt="Line Coverage">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748b" alt="MIT License"></a>
</p>

<p align="center">
  <strong>Rolling-origin demand forecasting backtester exposing future-feature leakage, seasonal regime-shift collapse, and inventory stockout censorship bias across 36 months of multi-SKU demand.</strong>
</p>

## The structural impossibility

Aggregate backtest error (`WMAPE` or `RMSE`) evaluated on historical order tables averages calm weeks with promotional surges and compares predictions against observed sales rather than uncensored demand. No matter how low that aggregate score looks, it structurally **cannot** answer three inventory-planning questions:

1. How much of a model's reported accuracy comes from shuffled cross-validation or centered rolling-window leakage peeking into future weeks?
2. When inventory stocks out (`true_demand > on_hand_units`), how severely does training on observed sales create an under-forecasting death spiral?
3. Why does a better, censorship-aware forecaster look **worse** on a naive observed-sales dashboard, and where does aggregate WMAPE mask post-shift regime bias?

## The uncomfortable numbers

Across the seeded **3,744 SKU-week observations** (24 SKUs x 156 weeks, Week-104 `+28%` structural regime shift, **27.16% stockout rate**):

- **Leaky validation fakes a 3.77x error understatement:** `leaky_kfold_eval` reports **3.85% observed WMAPE under leaky K-fold**, while strictly causal rolling-origin evaluation reveals **14.53% true rolling WMAPE** (**-9.66% under-forecasting bias**, **10.08% observed WMAPE under naive rolling**).
- **The Censorship Evaluation Paradox (unflattering on naive dashboards):** `censorship_aware_rolling` cuts true uncensored error to **12.14% true WMAPE under censorship-aware** (**-2.39 pp true WMAPE reduction**), recovers **29,425.9 recovered under-forecasted units**, and halves bias to **-5.0% residual bias**, **yet looks worse on observed sales** at **10.91% observed WMAPE under censorship-aware** (**+0.83 pp observed-sales penalty**) because predicting true demand above stockout caps is penalized by censored sales logs!
- **Stockout and post-shift regimes hide behind averages:** On stockout weeks, leaky K-fold shows **2.75% observed WMAPE on stockout weeks** while naive rolling suffers **19.5% true WMAPE on stockout weeks** (cut to **13.3% censorship-aware WMAPE on stockout weeks**), and post-shift weeks still carry **-7.31% post-shift bias** under naive rolling.

Credibility receipt: **72 tests** passing at **100.0% line coverage**, zero mandatory runtime dependencies, and all 21 figures are re-verified directly against this document by `tools/check_numbers.py` in CI.

## Quickstart

Prerequisites: Python 3.11+ and `make` (no scikit-learn, no XGBoost, no Prophet, no network required).

```bash
git clone https://github.com/deepikanaiduv/forecast-regime-guard.git
cd forecast-regime-guard
python3 -m pip install --no-deps -e .

# Reproduce the leakage illusion and censorship paradox table in one command
PYTHONPATH=src python3 -m forecast_regime_guard.cli audit --compare

# Gate a mode on true uncensored WMAPE <= 14.0% (exits 2 for naive_rolling_censored, 0 for censorship_aware)
PYTHONPATH=src python3 -m forecast_regime_guard.cli audit --gate-mode naive_rolling_censored

# Run full offline verification: hygiene, AST lint, 72 tests + 100% coverage, and README receipts
make verify
```

## 1. Leakage illusion vs. stockout censorship paradox (Exp 1)

| Backtest Mode | Observed WMAPE | True Uncensored WMAPE | True Bias | True RMSE | Under-Forecast Units |
| --- | ---: | ---: | ---: | ---: | ---: |
| `leaky_kfold_eval` | 3.85% | 8.63% | -5.44% | 52.46 | 58,780.0 |
| `naive_rolling_censored` | 10.08% | 14.53% | -9.66% | 72.59 | 101,029.8 |
| `censorship_aware_rolling` | 10.91% | 12.14% | -5.00% | 59.46 | 71,603.9 |

## 2. Regime-sliced WMAPE breakdown (Exp 2)

Slicing out-of-sample predictions across four operational regimes proves why aggregate averages hide stockout and regime-shift failures (see [ADR-001](docs/adr/ADR-001-rolling-origin-and-regime-sliced-wmape.md)):

| Regime Slice | SKU-Weeks | Leaky Obs WMAPE | Naive True WMAPE | Censorship-Aware True WMAPE | Naive True Bias | Aware True Bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `calm_pre_shift` | 852 | 4.94% | 12.08% | 12.38% | +2.30% | +3.86% |
| `promo_weeks` | 22 | 7.92% | 9.06% | 11.50% | -4.89% | +1.58% |
| `post_shift_regime` | 686 | 4.06% | 9.73% | 10.19% | -7.31% | -4.18% |
| `stockout_weeks` | 744 | 2.75% | 19.50% | 13.30% | -19.45% | -11.70% |

Notice the honest trade-off in `calm_pre_shift` (+0.30 pp slight over-forecasting from `+2.30%` to `+3.86%` bias) in exchange for slashing `stockout_weeks` error by `-6.20 pp`.

## 3. Inventory stockout severity sweep (Exp 3)

Sweeping `stockout_cap_ratio` from `1.60` (`0.0%` stockouts) down to `0.70` (`77.43%` stockouts):

| Cap Ratio | Stockout Rate | Naive True WMAPE | Naive True Bias | Censorship-Aware True WMAPE | Aware True Bias |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1.60 | 0.00% | 11.82% | -6.56% | 11.82% | -6.56% |
| 1.15 | 3.29% | 12.04% | -6.77% | 11.55% | -6.15% |
| 1.00 | 10.18% | 12.81% | -7.50% | 11.59% | -5.73% |
| 0.88 | 27.16% | 14.53% | -9.66% | 12.14% | -5.00% |
| 0.78 | 53.93% | 18.26% | -14.72% | 13.30% | -4.89% |
| 0.70 | 77.43% | 23.37% | -21.35% | 15.67% | -9.56% |

Under severe inventory scarcity (`0.70` cap), naive censored training deteriorates to **23.37% naive WMAPE at 0.70 cap** while causal imputation holds **15.67% censorship-aware WMAPE at 0.70 cap**.

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="forecast-regime-guard Architecture" width="100%">
</p>

```mermaid-source
flowchart LR
  P[36-Month Multi-SKU Panel<br/>24 SKUs x 156 Weeks] --> M1[Leaky 5-Fold CV<br/>Centered Future Feature]
  P --> M2[Naive Rolling Origin<br/>Raw Censored Sales]
  P --> M3[Censorship-Aware Rolling<br/>Causal Stockout Imputation]
  M1 & M2 & M3 --> EV[Regime-Sliced Evaluator<br/>Observed vs True WMAPE & Bias]
  EV --> DB[SQLite Views<br/>v_mode_wmape_summary & v_regime_wmape_breakdown]
```

## Evidence and interactive explorer

- **Interactive GitHub Pages Explorer:** Open [`docs/index.html`](https://deepikanaiduv.github.io/forecast-regime-guard/) for a zero-CDN browser explorer backed by the committed JSON receipts.

<p align="center">
  <img src="docs/charts/regime_wmape_breakdown.png" alt="Regime-Sliced WMAPE Across Backtest Modes" width="49%">
  <img src="docs/charts/stockout_severity_sweep.png" alt="Stockout Severity Sweep: Naive vs Censorship-Aware WMAPE" width="49%">
</p>

<p align="center">
  <img src="docs/video/demo.gif" alt="Terminal replay of forecast-regime-guard CLI and receipts check" width="90%">
</p>

*The GIF above is a deterministic replay of real captured stdout paced by measured execution ([MP4 version](docs/video/demo.mp4), [command manifest with exit codes](docs/video/manifest.json)).*

## What this cannot measure

Documented in full in [ADR-003](docs/adr/ADR-003-offline-demand-simulator-boundary.md):

- **Verified offline:** Shuffled K-fold future-feature leakage understatement, expanding-window causality, observed-vs-true WMAPE evaluation paradox, regime-sliced bias decomposition, and validation-before-import contracts for `xgboost` and `prophet`.
- **Requires live ERP / Redshift / BigQuery inventory logs:** Distinguishing true zero-demand weeks from unrecorded mid-week stockouts, modeling cross-SKU substitution/cannibalization, and nonlinear promo elasticity via optional XGBoost and Prophet backends.

## Layout, exit codes, and reproduction

```text
forecast-regime-guard/
├── config/default_policy.json     # SKU panel, regime shift, stockout cap, WMAPE gate
├── sql/                           # SQLite/Redshift schema + regime WMAPE views
├── src/forecast_regime_guard/     # Zero-dep simulator, Ridge solver, imputer, adapters, CLI
├── experiments/                   # 3 deterministic experiments writing docs/experiments/*.json
├── tests/                         # 72 property-named tests (100.0% line coverage)
├── tools/                         # AST linter, coverage runner, receipts, hygiene, evidence gen
└── docs/                          # Committed SVGs, charts, replay, 3 ADRs, metrics, Pages explorer
```

CLI exit codes (`python3 -m forecast_regime_guard.cli audit`):
- `0`: Audit completed and gated mode stayed within `max_allowed_true_wmape_pct`.
- `2`: Selected `--gate-mode` exceeded `max_allowed_true_wmape_pct`.
- `3`: Invalid CLI arguments or policy validation failure.

Make targets: `make hygiene`, `make lint`, `make test`, `make experiments`, `make receipts`, `make evidence`, and `make verify`.

## Tech stack and Architecture Decision Records

| Component | Role in `forecast-regime-guard` | Why chosen here |
| --- | --- | --- |
| Python 3.11+ stdlib | Partial-pivoting Ridge solver, Fourier harmonics, causal imputer | Zero-dependency deterministic backtests across Python 3.11 to 3.13 |
| SQLite + SQL views | Prediction persistence and regime-sliced WMAPE queries | Portable SQL (`sql/forecast_views.sql`) mirroring Redshift/BigQuery |
| Optional adapters (`adapters.py`) | `XGBRegressor` and `Prophet` bridges | Validation-before-import contracts verified without C++/Stan builds |
| `tools/run_tests.py` + `check_lint.py` | 72 property tests, 100.0% AST coverage, 100-char lint | Reproducible air-gapped JUnit XML and coverage JSON |
| Matplotlib + Pillow + ffmpeg | Regime & severity charts, social card, terminal replay | Regenerable evidence tied directly to `docs/metrics.json` |

ADRs:
- [ADR-001: Expanding-Window Rolling-Origin Backtests and Regime-Sliced WMAPE](docs/adr/ADR-001-rolling-origin-and-regime-sliced-wmape.md)
- [ADR-002: Causal Stockout Censorship Imputation and the Observed-Sales Eval Paradox](docs/adr/ADR-002-stockout-censorship-imputation-and-eval-paradox.md)
- [ADR-003: Offline Demand Simulator Boundary and Live ERP Inventory Requirements](docs/adr/ADR-003-offline-demand-simulator-boundary.md)

## The Pivot and future work

**Intentionally out of scope (The Pivot):** Hierarchical reconciliation (MinT / Bottom-Up across SKU-Store-Region trees) is excluded from v1 because leakage and stockout censorship corrupt SKU-level base forecasts before any hierarchy reconciliation runs. Trigger condition to add hierarchical reconciliation: when SKU-level censorship bias drops below 3% yet regional rollups still diverge from finance targets by >5%.

Next steps for v2:
- Add exponentially weighted recency decay (`lambda = 0.96`) in Ridge/XGBoost training to cut post-shift adaptation lag after Week 104.
- Add quantile pinball-loss evaluation (`p50`, `p90`) for safety-stock replenishment sizing.
- First metric to watch in production: weekly `true_bias_pct` on uncensored holdout stores alongside SKU-level `stockout_rate_pct`.
