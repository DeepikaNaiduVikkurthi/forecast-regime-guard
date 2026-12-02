"""Additional property tests pinning causality, regime slicing, and censorship invariants."""

from __future__ import annotations

import unittest

from forecast_regime_guard.config import ForecastPolicy, PanelConfig
from forecast_regime_guard.evaluator import REGIME_ORDER, run_forecast_audit
from forecast_regime_guard.forecaster import (
    fit_ridge,
    impute_censored_training_series,
    solve_linear_system,
)
from forecast_regime_guard.simulator import generate_demand_panel


class TestForecastInvariants(unittest.TestCase):
    def _small_policy(self, **kwargs) -> ForecastPolicy:
        return ForecastPolicy(
            panel=PanelConfig(num_skus=6, num_weeks=140, regime_shift_week=96, **kwargs)
        )

    def test_audit_is_bit_identical_across_repeated_runs(self) -> None:
        p = self._small_policy()
        r1 = run_forecast_audit(p)
        r2 = run_forecast_audit(p)
        for m in ("leaky_kfold_eval", "naive_rolling_censored", "censorship_aware_rolling"):
            self.assertEqual(r1.summaries[m].true_wmape_pct, r2.summaries[m].true_wmape_pct)
            self.assertEqual(r1.summaries[m].observed_wmape_pct, r2.summaries[m].observed_wmape_pct)

    def test_all_three_modes_evaluate_identical_number_of_sku_weeks(self) -> None:
        rep = run_forecast_audit(self._small_policy())
        counts = {s.sku_weeks for s in rep.summaries.values()}
        self.assertEqual(len(counts), 1)

    def test_every_prediction_is_strictly_positive(self) -> None:
        rep = run_forecast_audit(self._small_policy())
        for s in rep.summaries.values():
            for p in s.predictions:
                self.assertGreaterEqual(p.predicted_demand, 1.0)

    def test_zero_stockouts_makes_observed_wmape_equal_true_wmape(self) -> None:
        rep = run_forecast_audit(self._small_policy(stockout_cap_ratio=1.95))
        for s in rep.summaries.values():
            self.assertEqual(s.observed_wmape_pct, s.true_wmape_pct)

    def test_zero_stockouts_makes_naive_and_censorship_aware_identical(self) -> None:
        rep = run_forecast_audit(self._small_policy(stockout_cap_ratio=1.95))
        n = rep.summaries["naive_rolling_censored"]
        a = rep.summaries["censorship_aware_rolling"]
        self.assertEqual(n.true_wmape_pct, a.true_wmape_pct)
        self.assertEqual(n.true_bias_pct, a.true_bias_pct)

    def test_tighter_stockout_cap_increases_stockout_rate(self) -> None:
        p_loose = generate_demand_panel(
            PanelConfig(num_skus=6, num_weeks=120, regime_shift_week=90, stockout_cap_ratio=1.10)
        )
        p_tight = generate_demand_panel(
            PanelConfig(num_skus=6, num_weeks=120, regime_shift_week=90, stockout_cap_ratio=0.75)
        )
        self.assertGreater(p_tight.stockout_rate_pct, p_loose.stockout_rate_pct)

    def test_tighter_stockout_cap_worsens_naive_underforecast_bias(self) -> None:
        r_loose = run_forecast_audit(self._small_policy(stockout_cap_ratio=1.10))
        r_tight = run_forecast_audit(self._small_policy(stockout_cap_ratio=0.78))
        self.assertLess(
            r_tight.summaries["naive_rolling_censored"].true_bias_pct,
            r_loose.summaries["naive_rolling_censored"].true_bias_pct,
        )

    def test_all_four_regimes_are_populated_on_default_panel(self) -> None:
        rep = run_forecast_audit(self._small_policy())
        for reg in REGIME_ORDER:
            self.assertIn(reg, rep.summaries["naive_rolling_censored"].regimes)

    def test_regime_slice_counts_sum_to_total_evaluated_sku_weeks(self) -> None:
        rep = run_forecast_audit(self._small_policy())
        for s in rep.summaries.values():
            self.assertEqual(sum(r.sku_weeks for r in s.regimes.values()), s.sku_weeks)

    def test_stockout_regime_has_worse_true_wmape_than_calm_regime(self) -> None:
        rep = run_forecast_audit(self._small_policy())
        regs = rep.summaries["naive_rolling_censored"].regimes
        self.assertGreater(
            regs["stockout_weeks"].true_wmape_pct,
            regs["calm_pre_shift"].true_wmape_pct,
        )

    def test_post_shift_regime_has_negative_bias_under_positive_lift(self) -> None:
        rep = run_forecast_audit(self._small_policy(regime_lift_pct=0.35))
        regs = rep.summaries["naive_rolling_censored"].regimes
        self.assertLess(regs["post_shift_regime"].true_bias_pct, 0.0)

    def test_imputation_is_strictly_causal_when_future_weeks_are_mutated(self) -> None:
        panel = generate_demand_panel(PanelConfig(num_skus=2, num_weeks=120, regime_shift_week=90))
        rows = panel.by_sku["SKU-001"]
        imp_full = impute_censored_training_series(rows, 80)
        imp_trunc = impute_censored_training_series(rows[:80], 80)
        self.assertEqual(imp_full, imp_trunc)

    def test_higher_ridge_alpha_shrinks_non_intercept_weights(self) -> None:
        xs = [[1.0, float(i), float(i % 4)] for i in range(30)]
        ys = [5.0 + 2.0 * i + 3.0 * (i % 4) for i in range(30)]
        w_low = fit_ridge(xs, ys, alpha=0.01)
        w_high = fit_ridge(xs, ys, alpha=500.0)
        norm_low = w_low[1] ** 2 + w_low[2] ** 2
        norm_high = w_high[1] ** 2 + w_high[2] ** 2
        self.assertLess(norm_high, norm_low)

    def test_solve_linear_system_handles_row_pivoting_when_diagonal_is_zero(self) -> None:
        x = solve_linear_system([[0.0, 2.0], [3.0, 1.0]], [6.0, 9.0])
        self.assertAlmostEqual(x[0], 2.0, places=6)
        self.assertAlmostEqual(x[1], 3.0, places=6)

    def test_underforecast_units_is_non_negative(self) -> None:
        rep = run_forecast_audit(self._small_policy())
        for s in rep.summaries.values():
            self.assertGreaterEqual(s.underforecast_units, 0.0)

    def test_true_rmse_is_strictly_positive_under_noise(self) -> None:
        rep = run_forecast_audit(self._small_policy())
        for s in rep.summaries.values():
            self.assertGreater(s.true_rmse, 0.0)

    def test_different_seeds_generate_distinct_demand_trajectories(self) -> None:
        cfg = PanelConfig(num_skus=2, num_weeks=90, regime_shift_week=70)
        p1 = generate_demand_panel(cfg, seed=1)
        p2 = generate_demand_panel(cfg, seed=2)
        self.assertNotEqual(
            p1.by_sku["SKU-001"][0].true_demand,
            p2.by_sku["SKU-001"][0].true_demand,
        )

    def test_zero_regime_lift_reduces_post_shift_error(self) -> None:
        r_shift = run_forecast_audit(self._small_policy(regime_lift_pct=0.35))
        r_flat = run_forecast_audit(self._small_policy(regime_lift_pct=0.0))
        self.assertLess(
            r_flat.summaries["naive_rolling_censored"].regimes["post_shift_regime"].true_wmape_pct,
            r_shift.summaries["naive_rolling_censored"].regimes["post_shift_regime"].true_wmape_pct,
        )

    def test_sku_ids_are_zero_padded_in_order(self) -> None:
        panel = generate_demand_panel(PanelConfig(num_skus=3, num_weeks=90, regime_shift_week=70))
        self.assertEqual(panel.sku_ids, ("SKU-001", "SKU-002", "SKU-003"))

    def test_week_indices_are_contiguous_from_zero(self) -> None:
        panel = generate_demand_panel(PanelConfig(num_skus=2, num_weeks=90, regime_shift_week=70))
        self.assertEqual([r.week_idx for r in panel.by_sku["SKU-001"]], list(range(90)))

    def test_censorship_aware_reduces_true_rmse_vs_naive_on_default_panel(self) -> None:
        rep = run_forecast_audit(self._small_policy())
        self.assertLess(
            rep.summaries["censorship_aware_rolling"].true_rmse,
            rep.summaries["naive_rolling_censored"].true_rmse,
        )

    def test_multi_seed_censorship_aware_consistently_beats_naive_on_true_wmape(self) -> None:
        for seed in (7, 19, 42):
            pol = ForecastPolicy(
                seed=seed,
                panel=PanelConfig(num_skus=6, num_weeks=132, regime_shift_week=96),
            )
            rep = run_forecast_audit(pol)
            self.assertLess(
                rep.summaries["censorship_aware_rolling"].true_wmape_pct,
                rep.summaries["naive_rolling_censored"].true_wmape_pct,
            )

    def test_promo_flag_is_binary_across_all_rows(self) -> None:
        panel = generate_demand_panel(PanelConfig(num_skus=3, num_weeks=90, regime_shift_week=70))
        for rows in panel.by_sku.values():
            for r in rows:
                self.assertIn(r.promo_flag, (0, 1))
                self.assertIn(r.stockout_flag, (0, 1))

    def test_post_shift_flag_matches_regime_shift_week(self) -> None:
        panel = generate_demand_panel(PanelConfig(num_skus=2, num_weeks=90, regime_shift_week=70))
        for r in panel.by_sku["SKU-001"]:
            self.assertEqual(r.is_post_shift, r.week_idx >= 70)

    def test_leaky_kfold_uses_all_weeks_from_min_train_onward(self) -> None:
        pol = self._small_policy()
        rep = run_forecast_audit(pol)
        expected = pol.panel.num_skus * (pol.panel.num_weeks - pol.backtest.min_train_weeks)
        self.assertEqual(rep.summaries["leaky_kfold_eval"].sku_weeks, expected)

    def test_rolling_origin_modes_have_strictly_chronological_predictions_per_sku(self) -> None:
        rep = run_forecast_audit(self._small_policy())
        sku1 = [
            p.week_idx
            for p in rep.summaries["censorship_aware_rolling"].predictions
            if p.sku_id == "SKU-001"
        ]
        self.assertEqual(sku1, sorted(sku1))

    def test_observed_sales_wmape_is_non_negative(self) -> None:
        rep = run_forecast_audit(self._small_policy())
        for s in rep.summaries.values():
            self.assertGreaterEqual(s.observed_wmape_pct, 0.0)

    def test_stockout_rate_pct_is_between_zero_and_100(self) -> None:
        rep = run_forecast_audit(self._small_policy())
        self.assertTrue(0.0 <= rep.stockout_rate_pct <= 100.0)

    def test_naive_censored_underforecasts_on_stockout_weeks(self) -> None:
        rep = run_forecast_audit(self._small_policy())
        self.assertLess(
            rep.summaries["naive_rolling_censored"].regimes["stockout_weeks"].true_bias_pct,
            -10.0,
        )

    def test_censorship_aware_reduces_stockout_week_bias(self) -> None:
        rep = run_forecast_audit(self._small_policy())
        n_b = rep.summaries["naive_rolling_censored"].regimes["stockout_weeks"].true_bias_pct
        a_b = rep.summaries["censorship_aware_rolling"].regimes["stockout_weeks"].true_bias_pct
        self.assertGreater(a_b, n_b)


if __name__ == "__main__":
    unittest.main()
