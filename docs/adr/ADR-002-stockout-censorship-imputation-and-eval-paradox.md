# ADR-002: Causal Stockout Censorship Imputation and the Observed-Sales Eval Paradox

## Status
Accepted

## Context
When inventory stocks out (`true_demand > on_hand_units`), ERP order tables record capped `observed_sales = on_hand_units`. Training demand models directly on observed sales teaches the model to predict the inventory cap rather than true demand, causing an under-forecasting death spiral (-19.45% bias on stockout weeks).

## Decision
Impute censored training weeks causally (`impute_censored_training_series`) using strictly historical uncensored neighbor averages and promo uplift ratios before fitting each expanding window. Report BOTH observed-sales WMAPE and true-uncensored-demand WMAPE side by side.

## Consequences
- Cuts true WMAPE from 14.53% to 12.14% (-2.39 pp), recovers 29,425.9 under-forecasted units, and slashes stockout-week WMAPE from 19.5% to 13.3%.
- Surfaces an uncomfortable operational paradox: on a naive observed-sales dashboard, the censorship-aware model looks +0.83 pp WORSE (10.91% vs. 10.08% observed WMAPE) because predicting true demand above the inventory cap is penalized whenever evaluation scores against censored sales.
