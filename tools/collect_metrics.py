"""Collect verified test, coverage, and experiment metrics into docs/metrics.json."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "docs" / "experiments"
OUT_PATH = ROOT / "docs" / "metrics.json"


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"required report missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _run_cmd(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect verified forecast audit metrics.")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-experiments", action="store_true")
    args = parser.parse_args(argv)

    if not args.skip_tests:
        _run_cmd(
            [
                sys.executable,
                "tools/run_tests.py",
                "--junit",
                "reports/junit.xml",
                "--coverage-json",
                "reports/coverage.json",
            ]
        )

    if not args.skip_experiments:
        _run_cmd([sys.executable, "experiments/run_all.py"])

    cov = _load_json(ROOT / "reports" / "coverage.json")
    exp1 = _load_json(EXP_DIR / "exp1_leakage_and_censorship_audit.json")
    exp2 = _load_json(EXP_DIR / "exp2_regime_slice_breakdown.json")
    exp3 = _load_json(EXP_DIR / "exp3_stockout_severity_sweep.json")

    m = exp1["modes"]
    regs = {r["regime"]: r for r in exp2["regimes"]}
    sev = {r["stockout_cap_ratio"]: r for r in exp3["sweep"]}

    metrics = {
        "tests_total": cov["tests_total"],
        "coverage_line_pct": cov["coverage_line_pct"],
        "total_rows": exp1["total_rows"],
        "stockout_rate_pct": exp1["stockout_rate_pct"],
        "leaky_obs_wmape_pct": m["leaky_kfold_eval"]["observed_wmape_pct"],
        "naive_obs_wmape_pct": m["naive_rolling_censored"]["observed_wmape_pct"],
        "naive_true_wmape_pct": m["naive_rolling_censored"]["true_wmape_pct"],
        "naive_true_bias_pct": m["naive_rolling_censored"]["true_bias_pct"],
        "aware_obs_wmape_pct": m["censorship_aware_rolling"]["observed_wmape_pct"],
        "aware_true_wmape_pct": m["censorship_aware_rolling"]["true_wmape_pct"],
        "aware_true_bias_pct": m["censorship_aware_rolling"]["true_bias_pct"],
        "leakage_ratio": exp1["leakage_understatement_ratio"],
        "obs_paradox_pp": exp1["observed_wmape_paradox_delta_pp"],
        "true_improve_pp": exp1["true_wmape_improvement_pp"],
        "recovered_units": exp1["recovered_underforecast_units"],
        "stockout_leaky_obs_wmape": regs["stockout_weeks"]["leaky_kfold_eval"][
            "observed_wmape_pct"
        ],
        "stockout_naive_true_wmape": regs["stockout_weeks"]["naive_rolling_censored"][
            "true_wmape_pct"
        ],
        "stockout_aware_true_wmape": regs["stockout_weeks"]["censorship_aware_rolling"][
            "true_wmape_pct"
        ],
        "post_shift_naive_bias": regs["post_shift_regime"]["naive_rolling_censored"][
            "true_bias_pct"
        ],
        "sev070_naive_true_wmape": sev[0.7]["naive_true_wmape_pct"],
        "sev070_aware_true_wmape": sev[0.7]["aware_true_wmape_pct"],
    }

    anchors = {
        "tests_total": ["{} tests"],
        "coverage_line_pct": ["{}% line coverage"],
        "total_rows": ["{} SKU-week observations"],
        "stockout_rate_pct": ["{}% stockout rate"],
        "leaky_obs_wmape_pct": ["{}% observed WMAPE under leaky K-fold"],
        "naive_obs_wmape_pct": ["{}% observed WMAPE under naive rolling"],
        "naive_true_wmape_pct": ["{}% true rolling WMAPE"],
        "naive_true_bias_pct": ["{}% under-forecasting bias"],
        "aware_obs_wmape_pct": ["{}% observed WMAPE under censorship-aware"],
        "aware_true_wmape_pct": ["{}% true WMAPE under censorship-aware"],
        "aware_true_bias_pct": ["{}% residual bias"],
        "leakage_ratio": ["{}x error understatement"],
        "obs_paradox_pp": ["+{} pp observed-sales penalty"],
        "true_improve_pp": ["-{} pp true WMAPE reduction"],
        "recovered_units": ["{} recovered under-forecasted units"],
        "stockout_leaky_obs_wmape": ["{}% observed WMAPE on stockout weeks"],
        "stockout_naive_true_wmape": ["{}% true WMAPE on stockout weeks"],
        "stockout_aware_true_wmape": ["{}% censorship-aware WMAPE on stockout weeks"],
        "post_shift_naive_bias": ["{}% post-shift bias"],
        "sev070_naive_true_wmape": ["{}% naive WMAPE at 0.70 cap"],
        "sev070_aware_true_wmape": ["{}% censorship-aware WMAPE at 0.70 cap"],
    }

    payload = {
        "metrics": metrics,
        "anchors": anchors,
        "checked_documents": [
            "README.md",
            "CHANGELOG.md",
            "docs/adr/ADR-001-rolling-origin-and-regime-sliced-wmape.md",
            "docs/adr/ADR-002-stockout-censorship-imputation-and-eval-paradox.md",
            "docs/adr/ADR-003-offline-demand-simulator-boundary.md",
        ],
        "note": "Every value is produced by running the test suite and deterministic experiments.",
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(metrics)} verified metrics to {OUT_PATH.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
