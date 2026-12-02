-- Analytical SQL views for observed-vs-true WMAPE and regime-sliced bias.

CREATE VIEW IF NOT EXISTS v_mode_wmape_summary AS
SELECT
    run_id,
    mode_name,
    COUNT(*) AS sku_weeks,
    ROUND(
        100.0 * SUM(ABS(observed_sales - predicted_demand)) / NULLIF(SUM(observed_sales), 0),
        2
    ) AS observed_wmape_pct,
    ROUND(
        100.0 * SUM(ABS(true_demand - predicted_demand)) / NULLIF(SUM(true_demand), 0),
        2
    ) AS true_wmape_pct,
    ROUND(
        100.0 * SUM(predicted_demand - true_demand) / NULLIF(SUM(true_demand), 0),
        2
    ) AS true_bias_pct
FROM forecast_predictions
GROUP BY run_id, mode_name;

CREATE VIEW IF NOT EXISTS v_regime_wmape_breakdown AS
SELECT
    run_id,
    mode_name,
    regime,
    COUNT(*) AS sku_weeks,
    ROUND(
        100.0 * SUM(ABS(true_demand - predicted_demand)) / NULLIF(SUM(true_demand), 0),
        2
    ) AS true_wmape_pct,
    ROUND(
        100.0 * SUM(predicted_demand - true_demand) / NULLIF(SUM(true_demand), 0),
        2
    ) AS true_bias_pct
FROM forecast_predictions
GROUP BY run_id, mode_name, regime;
