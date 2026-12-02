"""Property tests for XGBoost/Prophet adapters and CLI exit codes."""

from __future__ import annotations

import builtins
import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from forecast_regime_guard.adapters import (
    AdapterValidationError,
    fit_prophet_forecaster,
    fit_xgboost_forecaster,
)
from forecast_regime_guard.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestAdapters(unittest.TestCase):
    def test_xgboost_validation_runs_before_optional_import(self) -> None:
        real_import = builtins.__import__

        def refuse(name: str, *args, **kwargs):
            if name.startswith("xgboost"):
                raise ModuleNotFoundError("No module named 'xgboost'")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = refuse
        try:
            with self.assertRaises(AdapterValidationError):
                fit_xgboost_forecaster([], [])
            with self.assertRaises(AdapterValidationError):
                fit_xgboost_forecaster([[1.0]], [1.0, 2.0])
            with self.assertRaises(AdapterValidationError):
                fit_xgboost_forecaster([[1.0], [1.0, 2.0]], [1.0, 2.0])
            with self.assertRaises(AdapterValidationError):
                fit_xgboost_forecaster([[1.0]], [1.0], max_depth=0)
            with self.assertRaises(AdapterValidationError):
                fit_xgboost_forecaster([[1.0]], [1.0], n_estimators=5)
        finally:
            builtins.__import__ = real_import

    def test_xgboost_adapter_fits_with_fake_backend(self) -> None:
        fake_xgb = types.ModuleType("xgboost")

        class _FakeXGB:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.fitted = False

            def fit(self, x, y):
                self.fitted = True

        fake_xgb.XGBRegressor = _FakeXGB
        old = sys.modules.get("xgboost")
        sys.modules["xgboost"] = fake_xgb
        try:
            m = fit_xgboost_forecaster([[1.0, 2.0], [2.0, 3.0]], [10.0, 20.0])
            self.assertTrue(m.fitted)
        finally:
            if old is None:
                sys.modules.pop("xgboost", None)
            else:
                sys.modules["xgboost"] = old

    def test_prophet_validation_runs_before_optional_import(self) -> None:
        real_import = builtins.__import__

        def refuse(name: str, *args, **kwargs):
            if name.startswith("prophet"):
                raise ModuleNotFoundError("No module named 'prophet'")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = refuse
        try:
            with self.assertRaises(AdapterValidationError):
                fit_prophet_forecaster([], [])
            with self.assertRaises(AdapterValidationError):
                fit_prophet_forecaster(["2026-01-01"], [1.0, 2.0])
            with self.assertRaises(AdapterValidationError):
                fit_prophet_forecaster(["2026-01-01"] * 5, [1.0] * 5)
            with self.assertRaises(AdapterValidationError):
                fit_prophet_forecaster(["2026-01-01"] * 12, [1.0] * 12, seasonality_mode="bad")
        finally:
            builtins.__import__ = real_import

    def test_prophet_adapter_fits_with_fake_backend(self) -> None:
        fake_p = types.ModuleType("prophet")

        class _FakeProphet:
            def __init__(self, seasonality_mode="multiplicative"):
                self.seasonality_mode = seasonality_mode
                self.fitted = False

            def fit(self, df):
                self.fitted = True

        fake_p.Prophet = _FakeProphet
        old = sys.modules.get("prophet")
        sys.modules["prophet"] = fake_p
        try:
            m = fit_prophet_forecaster([f"2026-01-{i + 1:02d}" for i in range(12)], [10.0] * 12)
            self.assertTrue(m.fitted)
        finally:
            if old is None:
                sys.modules.pop("prophet", None)
            else:
                sys.modules["prophet"] = old


class TestCLI(unittest.TestCase):
    def test_cli_compare_and_sqlite_export_return_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "fcst.sqlite"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["audit", "--compare", "--sqlite-out", str(db)])
            self.assertEqual(rc, 0)
            self.assertIn("censorship_aware_rolling", buf.getvalue())
            self.assertTrue(db.is_file())

    def test_cli_json_returns_all_three_modes(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["audit", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["num_skus"], 24)
        self.assertIn("censorship_aware_rolling", data["modes"])

    def test_cli_gate_returns_exit_2_for_naive_censored_and_0_for_censorship_aware(self) -> None:
        buf1 = io.StringIO()
        with redirect_stdout(buf1):
            rc_fail = main(["audit", "--gate-mode", "naive_rolling_censored"])
        self.assertEqual(rc_fail, 2)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc_ok = main(["audit", "--gate-mode", "censorship_aware_rolling"])
        self.assertEqual(rc_ok, 0)

    def test_cli_returns_exit_3_on_missing_policy(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err):
            rc = main(["audit", "--policy", str(REPO_ROOT / "config" / "missing.json")])
        self.assertEqual(rc, 3)


if __name__ == "__main__":
    unittest.main()
