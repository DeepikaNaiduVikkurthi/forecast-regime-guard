"""Property tests for demand simulator, Ridge solver, censorship imputer, and evaluator."""

from __future__ import annotations

import unittest

from forecast_regime_guard.config import ForecastPolicy, PanelConfig
from forecast_regime_guard.evaluator import run_forecast_audit
from forecast_regime_guard.forecaster import (
    build_feature_vector,
    fit_ridge,
    impute_censored_training_series,
    predict_row,
    solve_linear_system,
)
from forecast_regime_guard.simulator import generate_demand_panel


class TestForecasterAndSimulator(unittest.TestCase):
    def test_demand_panel_generation_is_bit_identical_for_same_seed(self) -> None:
        cfg = PanelConfig(num_skus=6, num_weeks=120, regime_shift_week=90)
        p1 = generate_demand_panel(cfg, seed=42)
        p2 = generate_demand_panel(cfg, seed=42)
        self.assertEqual(p1.by_sku, p2.by_sku)
        self.assertEqual(p1.total_rows, 6 * 120)

    def test_observed_sales_never_exceed_true_demand_or_on_hand(self) -> None:
        panel = generate_demand_panel(PanelConfig(num_skus=8, num_weeks=120, regime_shift_week=90))
        for rows in panel.by_sku.values():
            for r in rows:
                self.assertLessEqual(r.observed_sales, r.true_demand)
                self.assertLessEqual(r.observed_sales, r.on_hand_units)
                if r.stockout_flag == 1:
                    self.assertEqual(r.observed_sales, r.on_hand_units)
                    self.assertGreater(r.true_demand, r.on_hand_units)

    def test_high_stockout_cap_ratio_yields_zero_stockouts(self) -> None:
        panel = generate_demand_panel(
            PanelConfig(num_skus=4, num_weeks=100, regime_shift_week=80, stockout_cap_ratio=1.9)
        )
        self.assertEqual(panel.stockout_rows, 0)
        self.assertEqual(panel.stockout_rate_pct, 0.0)

    def test_solve_linear_system_recovers_exact_solution_and_rejects_singular(self) -> None:
        x = solve_linear_system([[2.0, 1.0], [1.0, 3.0]], [5.0, 10.0])
        self.assertAlmostEqual(x[0], 1.0, places=6)
        self.assertAlmostEqual(x[1], 3.0, places=6)
        with self.assertRaises(ValueError):
            solve_linear_system([[1.0, 1.0], [2.0, 2.0]], [2.0, 4.0])

    def test_fit_ridge_and_predict_row_recover_linear_trend(self) -> None:
        xs = [[1.0, float(i)] for i in range(20)]
        ys = [10.0 + 3.0 * i for i in range(20)]
        w = fit_ridge(xs, ys, alpha=1e-4)
        self.assertAlmostEqual(w[0], 10.0, places=2)
        self.assertAlmostEqual(w[1], 3.0, places=2)
        self.assertAlmostEqual(predict_row(w, [1.0, 10.0]), 40.0, places=1)
        self.assertEqual(predict_row([-100.0, 0.0], [1.0, 1.0]), 1.0)

    def test_impute_censored_training_series_lifts_only_stockout_weeks(self) -> None:
        panel = generate_demand_panel(PanelConfig(num_skus=4, num_weeks=120, regime_shift_week=90))
        rows = panel.by_sku["SKU-001"]
        repaired = impute_censored_training_series(rows, 100)
        self.assertEqual(len(repaired), 100)
        for idx in range(100):
            if rows[idx].stockout_flag == 0:
                self.assertEqual(repaired[idx], rows[idx].observed_sales)
            else:
                self.assertGreater(repaired[idx], rows[idx].observed_sales)

    def test_feature_vector_length_grows_by_one_when_leaky_future_enabled(self) -> None:
        panel = generate_demand_panel(PanelConfig(num_skus=2, num_weeks=100, regime_shift_week=80))
        rows = panel.by_sku["SKU-001"]
        series = [r.observed_sales for r in rows]
        clean_v = build_feature_vector(series, rows, 60, include_leaky_future=False)
        leaky_v = build_feature_vector(series, rows, 60, include_leaky_future=True)
        self.assertEqual(len(clean_v), 10)
        self.assertEqual(len(leaky_v), 11)

    def test_leaky_kfold_understates_error_and_censorship_aware_cuts_true_wmape(self) -> None:
        pol = ForecastPolicy(panel=PanelConfig(num_skus=8, num_weeks=156, regime_shift_week=104))
        rep = run_forecast_audit(pol)
        leaky = rep.summaries["leaky_kfold_eval"]
        naive = rep.summaries["naive_rolling_censored"]
        aware = rep.summaries["censorship_aware_rolling"]

        self.assertLess(leaky.observed_wmape_pct, naive.true_wmape_pct)
        self.assertLess(aware.true_wmape_pct, naive.true_wmape_pct)
        self.assertGreater(aware.true_bias_pct, naive.true_bias_pct)
        self.assertLess(aware.underforecast_units, naive.underforecast_units)


    def test_solve_linear_system_handles_3x3_identity(self) -> None:
        eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        x = solve_linear_system(eye, [4.0, 5.0, 6.0])
        self.assertEqual(x, [4.0, 5.0, 6.0])

    def test_predict_row_floors_negative_predictions_at_one(self) -> None:
        self.assertEqual(predict_row([-50.0, -2.0], [1.0, 10.0]), 1.0)

    def test_build_feature_vector_intercept_is_always_one(self) -> None:
        panel = generate_demand_panel(PanelConfig(num_skus=2, num_weeks=90, regime_shift_week=70))
        rows = panel.by_sku["SKU-001"]
        vec = build_feature_vector([r.observed_sales for r in rows], rows, 60)
        self.assertEqual(vec[0], 1.0)

    def test_build_feature_vector_promo_slot_matches_row_flag(self) -> None:
        panel = generate_demand_panel(PanelConfig(num_skus=2, num_weeks=90, regime_shift_week=70))
        rows = panel.by_sku["SKU-001"]
        vec = build_feature_vector([r.observed_sales for r in rows], rows, 60)
        self.assertEqual(vec[6], float(rows[60].promo_flag))

    def test_demand_panel_true_demand_is_always_at_least_ten(self) -> None:
        panel = generate_demand_panel(PanelConfig(num_skus=4, num_weeks=90, regime_shift_week=70))
        for rows in panel.by_sku.values():
            for r in rows:
                self.assertGreaterEqual(r.true_demand, 10.0)

    def test_demand_panel_on_hand_units_is_always_at_least_ten(self) -> None:
        panel = generate_demand_panel(PanelConfig(num_skus=4, num_weeks=90, regime_shift_week=70))
        for rows in panel.by_sku.values():
            for r in rows:
                self.assertGreaterEqual(r.on_hand_units, 10.0)

    def test_impute_series_preserves_length_for_arbitrary_cutoff(self) -> None:
        panel = generate_demand_panel(PanelConfig(num_skus=2, num_weeks=90, regime_shift_week=70))
        rows = panel.by_sku["SKU-001"]
        self.assertEqual(len(impute_censored_training_series(rows, 55)), 55)

    def test_fit_ridge_handles_constant_target_series(self) -> None:
        xs = [[1.0, float(i)] for i in range(10)]
        ys = [42.0] * 10
        w = fit_ridge(xs, ys, alpha=1.0)
        self.assertAlmostEqual(w[0], 42.0, places=3)
        self.assertAlmostEqual(w[1], 0.0, places=3)

if __name__ == "__main__":
    unittest.main()
