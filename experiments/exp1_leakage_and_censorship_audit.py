"""Experiment 1: Leaky K-fold vs. naive rolling censored vs. censorship-aware rolling."""

from __future__ import annotations

import json
from pathlib import Path

from forecast_regime_guard.config import load_policy
from forecast_regime_guard.evaluator import MODE_NAMES, run_forecast_audit

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "docs" / "experiments" / "exp1_leakage_and_censorship_audit.json"


def run() -> dict:
    policy = load_policy(ROOT / "config" / "default_policy.json")
    report = run_forecast_audit(policy)

    leaky = report.summaries["leaky_kfold_eval"]
    naive = report.summaries["naive_rolling_censored"]
    aware = report.summaries["censorship_aware_rolling"]

    payload = {
        "experiment": "exp1_leakage_and_censorship_audit",
        "seed": policy.seed,
        "num_skus": report.num_skus,
        "num_weeks": report.num_weeks,
        "total_rows": report.total_rows,
        "stockout_rate_pct": report.stockout_rate_pct,
        "leakage_understatement_ratio": round(
            naive.true_wmape_pct / leaky.observed_wmape_pct, 2
        ),
        "observed_wmape_paradox_delta_pp": round(
            aware.observed_wmape_pct - naive.observed_wmape_pct, 2
        ),
        "true_wmape_improvement_pp": round(
            naive.true_wmape_pct - aware.true_wmape_pct, 2
        ),
        "recovered_underforecast_units": round(
            naive.underforecast_units - aware.underforecast_units, 1
        ),
        "modes": {
            m: {
                "sku_weeks": report.summaries[m].sku_weeks,
                "observed_wmape_pct": report.summaries[m].observed_wmape_pct,
                "true_wmape_pct": report.summaries[m].true_wmape_pct,
                "true_rmse": report.summaries[m].true_rmse,
                "true_bias_pct": report.summaries[m].true_bias_pct,
                "underforecast_units": report.summaries[m].underforecast_units,
            }
            for m in MODE_NAMES
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
