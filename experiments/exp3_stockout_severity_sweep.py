"""Experiment 3: Inventory stockout severity sweep comparing naive vs. censorship-aware rolling."""

from __future__ import annotations

import json
from pathlib import Path

from forecast_regime_guard.config import load_policy
from forecast_regime_guard.evaluator import run_forecast_audit

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "docs" / "experiments" / "exp3_stockout_severity_sweep.json"


def run() -> dict:
    base = load_policy(ROOT / "config" / "default_policy.json")
    caps = (1.60, 1.15, 1.00, 0.88, 0.78, 0.70)
    sweep: list[dict] = []

    for cap in caps:
        pol = base.with_overrides(stockout_cap_ratio=cap)
        rep = run_forecast_audit(pol)
        naive = rep.summaries["naive_rolling_censored"]
        aware = rep.summaries["censorship_aware_rolling"]
        sweep.append(
            {
                "stockout_cap_ratio": cap,
                "stockout_rate_pct": rep.stockout_rate_pct,
                "naive_true_wmape_pct": naive.true_wmape_pct,
                "naive_true_bias_pct": naive.true_bias_pct,
                "aware_true_wmape_pct": aware.true_wmape_pct,
                "aware_true_bias_pct": aware.true_bias_pct,
                "aware_obs_wmape_pct": aware.observed_wmape_pct,
            }
        )

    payload = {
        "experiment": "exp3_stockout_severity_sweep",
        "seed": base.seed,
        "sweep": sweep,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
