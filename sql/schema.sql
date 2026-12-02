-- Schema for storing multi-SKU rolling-origin forecast predictions and regime slices.

CREATE TABLE IF NOT EXISTS forecast_runs (
    run_id TEXT PRIMARY KEY,
    created_utc TEXT NOT NULL,
    seed INTEGER NOT NULL,
    num_skus INTEGER NOT NULL,
    num_weeks INTEGER NOT NULL,
    regime_shift_week INTEGER NOT NULL,
    stockout_cap_ratio REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS forecast_predictions (
    run_id TEXT NOT NULL,
    mode_name TEXT NOT NULL,
    sku_id TEXT NOT NULL,
    week_idx INTEGER NOT NULL,
    regime TEXT NOT NULL,
    promo_flag INTEGER NOT NULL,
    stockout_flag INTEGER NOT NULL,
    observed_sales REAL NOT NULL,
    true_demand REAL NOT NULL,
    predicted_demand REAL NOT NULL,
    PRIMARY KEY (run_id, mode_name, sku_id, week_idx),
    FOREIGN KEY (run_id) REFERENCES forecast_runs(run_id)
);

CREATE INDEX IF NOT EXISTS idx_fpred_mode_regime
    ON forecast_predictions (run_id, mode_name, regime);
