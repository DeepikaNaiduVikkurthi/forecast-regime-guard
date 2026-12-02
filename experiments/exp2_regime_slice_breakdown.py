"""Experiment 2: Regime-sliced WMAPE and bias across calm, promo, post-shift, and stockout weeks."""

from __future__ import annotations

import json
from pathlib import Path

from forecast_regime_guard.config import load_policy
from forecast_regime_guard.evaluator import MODE_NAMES, REGIME_ORDER, run_forecast_audit

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "docs" / "experiments" / "exp2_regime_slice_breakdown.json"


def run() -> dict:
    policy = load_policy(ROOT / "config" / "default_policy.json")
    report = run_forecast_audit(policy)

    rows: list[dict] = []
    for reg in REGIME_ORDER:
        entry: dict = {"regime": reg}
        for mode in MODE_NAMES:
            sl = report.summaries[mode].regimes[reg]
            entry[mode] = {
                "sku_weeks": sl.sku_weeks,
                "observed_wmape_pct": sl.observed_wmape_pct,
                "true_wmape_pct": sl.true_wmape_pct,
                "true_bias_pct": sl.true_bias_pct,
            }
        rows.append(entry)

    payload = {
        "experiment": "exp2_regime_slice_breakdown",
        "seed": policy.seed,
        "regimes": rows,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
