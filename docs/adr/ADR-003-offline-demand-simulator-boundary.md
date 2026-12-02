# ADR-003: Offline Demand Simulator Boundary and Live ERP Inventory Requirements

## Status
Accepted

## Context
A seeded 36-month multi-SKU demand panel knows the exact uncensored `true_demand` on every stockout week, allowing direct verification of censorship bias. Production retail warehouses only observe `observed_sales`, daily on-hand snapshots, and web out-of-stock telemetry.

## Decision
Record the exact boundary between verified offline proofs and live production requirements:
1. **Verified offline:** Shuffled K-fold future-feature leakage understatement (3.77x), expanding-window causality, observed-vs-true WMAPE evaluation paradox (+0.83 pp observed penalty for -2.39 pp true error reduction), regime-sliced bias decomposition, and Ridge/XGBoost/Prophet adapter input contracts.
2. **Requires live ERP / Redshift / BigQuery inventory logs:** Distinguishing true zero-demand weeks from unrecorded mid-week stockouts, modeling cross-SKU substitution and cannibalization when an item stocks out, and fitting nonlinear promo interactions via optional `xgboost` and `prophet` adapters (`src/forecast_regime_guard/adapters.py`).

## Consequences
- Teams deploying censorship-aware forecasting know why evaluation pipelines must exclude known stockout weeks (or evaluate on uncensored holdout stores) rather than scoring against raw capped sales.
