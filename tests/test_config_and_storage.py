"""Property tests for ForecastPolicy validation, overrides, and SQLite views."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from forecast_regime_guard.config import (
    BacktestConfig,
    ForecastPolicy,
    PanelConfig,
    PolicyError,
    load_policy,
)
from forecast_regime_guard.evaluator import run_forecast_audit
from forecast_regime_guard.storage import persist_forecast_report, query_mode_wmape

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPolicyValidation(unittest.TestCase):
    def test_default_policy_loads_and_validates(self) -> None:
        p = load_policy(REPO_ROOT / "config" / "default_policy.json")
        self.assertEqual(p.seed, 42)
        self.assertEqual(p.panel.num_skus, 24)
        self.assertEqual(p.panel.num_weeks, 156)

    def test_missing_policy_raises_policy_error(self) -> None:
        with self.assertRaises(PolicyError):
            load_policy(REPO_ROOT / "config" / "missing.json")

    def test_malformed_json_raises_policy_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.json"
            p.write_text("{bad", encoding="utf-8")
            with self.assertRaises(PolicyError):
                load_policy(p)

    def test_non_object_root_raises_policy_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "list.json"
            p.write_text("[1, 2]", encoding="utf-8")
            with self.assertRaises(PolicyError):
                load_policy(p)

    def test_non_object_section_raises_policy_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sec.json"
            p.write_text(json.dumps({"panel": "bad"}), encoding="utf-8")
            with self.assertRaises(PolicyError):
                load_policy(p)

    def test_unknown_field_raises_policy_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "extra.json"
            p.write_text(json.dumps({"panel": {"nope": 1}}), encoding="utf-8")
            with self.assertRaises(PolicyError):
                load_policy(p)

    def test_negative_seed_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            ForecastPolicy(seed=-1).validate()

    def test_invalid_num_skus_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            ForecastPolicy(panel=PanelConfig(num_skus=1)).validate()

    def test_too_few_weeks_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            ForecastPolicy(panel=PanelConfig(num_weeks=40)).validate()

    def test_invalid_regime_shift_week_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            ForecastPolicy(panel=PanelConfig(regime_shift_week=20)).validate()

    def test_invalid_regime_lift_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            ForecastPolicy(panel=PanelConfig(regime_lift_pct=-0.8)).validate()

    def test_invalid_stockout_cap_ratio_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            ForecastPolicy(panel=PanelConfig(stockout_cap_ratio=0.1)).validate()

    def test_invalid_min_train_weeks_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            ForecastPolicy(backtest=BacktestConfig(min_train_weeks=30)).validate()

    def test_invalid_eval_step_weeks_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            ForecastPolicy(backtest=BacktestConfig(eval_step_weeks=0)).validate()

    def test_non_positive_ridge_alpha_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            ForecastPolicy(backtest=BacktestConfig(ridge_alpha=0.0)).validate()

    def test_invalid_max_wmape_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            ForecastPolicy(backtest=BacktestConfig(max_allowed_true_wmape_pct=0.0)).validate()

    def test_with_overrides_returns_new_validated_policy(self) -> None:
        base = ForecastPolicy()
        mod = base.with_overrides(stockout_cap_ratio=1.1, regime_lift_pct=0.1, ridge_alpha=2.0)
        self.assertEqual(mod.panel.stockout_cap_ratio, 1.1)
        self.assertEqual(mod.panel.regime_lift_pct, 0.1)
        self.assertEqual(mod.backtest.ridge_alpha, 2.0)
        self.assertEqual(base.panel.stockout_cap_ratio, 0.88)


class TestSQLiteStorage(unittest.TestCase):
    def test_persist_and_query_views_match_python_wmape(self) -> None:
        pol = ForecastPolicy(panel=PanelConfig(num_skus=4, num_weeks=120, regime_shift_week=90))
        rep = run_forecast_audit(pol)
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "fcst.sqlite"
            persist_forecast_report(rep, db, run_id="r1")
            persist_forecast_report(rep, db, run_id="r1")
            rows = query_mode_wmape(db, "r1")
            self.assertEqual(len(rows), 3)
            for row in rows:
                s = rep.summaries[row["mode_name"]]
                self.assertAlmostEqual(row["true_wmape_pct"], s.true_wmape_pct, places=1)
                self.assertAlmostEqual(row["observed_wmape_pct"], s.observed_wmape_pct, places=1)

            conn = sqlite3.connect(str(db))
            try:
                reg_rows = conn.execute(
                    "SELECT COUNT(*) FROM v_regime_wmape_breakdown WHERE run_id = ?",
                    ("r1",),
                ).fetchone()
                self.assertGreaterEqual(reg_rows[0], 6)
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
