# ADR-001: Expanding-Window Rolling-Origin Backtests and Regime-Sliced WMAPE

## Status
Accepted

## Context
Random K-fold cross-validation and centered rolling-window features leak future demand into historical predictions, manufacturing artificially low validation errors (3.85% observed WMAPE in Experiment 1 vs. 14.53% true rolling WMAPE). Even under proper rolling-origin validation, a single aggregate WMAPE averages calm pre-shift weeks with promotional surges and structural regime shifts.

## Decision
Enforce strictly causal expanding-window backtesting (`_eval_rolling_origin`) where every forecast horizon rolls forward using its own causal lags, and slice every run into four operational regimes (`calm_pre_shift`, `promo_weeks`, `post_shift_regime`, `stockout_weeks`) persisted in SQLite (`v_regime_wmape_breakdown`).

## Consequences
- Exposes the 3.77x error understatement of leaky K-fold validation immediately.
- Shows that a +28% Week-104 structural shift leaves -7.31% post-shift bias on naive rolling models even while aggregate observed error looks acceptable.
