"""Command-line interface with leakage vs. censorship comparison tables and exit codes.

Exit codes:
  0  Audit completed and gated mode met max_allowed_true_wmape_pct.
  2  Selected --gate-mode exceeded max_allowed_true_wmape_pct.
  3  Invalid CLI arguments or policy validation failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from forecast_regime_guard.config import ForecastPolicy, PolicyError, load_policy
from forecast_regime_guard.evaluator import (
    MODE_NAMES,
    ForecastAuditReport,
    run_forecast_audit,
)
from forecast_regime_guard.storage import persist_forecast_report

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "default_policy.json"


def _format_report(report: ForecastAuditReport) -> str:
    p = report.policy.panel
    lines = [
        "Demand Forecasting Leakage, Regime-Shift & Stockout Censorship Audit",
        (
            f"Panel: {report.num_skus} SKUs x {report.num_weeks} weeks "
            f"({report.total_rows:,d} rows) | shift=week {p.regime_shift_week} "
            f"(+{p.regime_lift_pct * 100:.0f}%) | stockout_rate={report.stockout_rate_pct:.2f}%"
        ),
        "",
        (
            f"{'Backtest Mode':<28} {'Obs WMAPE':>10} {'True WMAPE':>11} "
            f"{'True Bias':>10} {'True RMSE':>10} {'Under-Fcst':>12}"
        ),
        f"{'-' * 28} {'-' * 10} {'-' * 11} {'-' * 10} {'-' * 10} {'-' * 12}",
    ]
    for mode in MODE_NAMES:
        s = report.summaries[mode]
        lines.append(
            f"{mode:<28} {s.observed_wmape_pct:>9.2f}% {s.true_wmape_pct:>10.2f}% "
            f"{s.true_bias_pct:>+9.2f}% {s.true_rmse:>10.2f} {s.underforecast_units:>12,.1f}"
        )

    leaky = report.summaries["leaky_kfold_eval"]
    naive = report.summaries["naive_rolling_censored"]
    aware = report.summaries["censorship_aware_rolling"]
    lines.extend(
        [
            "",
            (
                f"Leakage illusion: leaky K-fold reports {leaky.observed_wmape_pct:.2f}% "
                f"observed WMAPE vs {naive.true_wmape_pct:.2f}% true rolling WMAPE"
            ),
            (
                f"Censorship paradox: censorship-aware cuts true WMAPE "
                f"{naive.true_wmape_pct:.2f}% -> {aware.true_wmape_pct:.2f}% and bias "
                f"{naive.true_bias_pct:+.2f}% -> {aware.true_bias_pct:+.2f}%, "
                f"while observed WMAPE shifts {naive.observed_wmape_pct:.2f}% -> "
                f"{aware.observed_wmape_pct:.2f}%"
            ),
        ]
    )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="forecast-regime-guard",
        description="Rolling-origin forecast leakage, regime-shift, and censorship audit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    audit_p = sub.add_parser("audit", help="Run paired leakage and censorship backtest.")
    audit_p.add_argument("--policy", default=str(DEFAULT_POLICY_PATH))
    audit_p.add_argument("--stockout-cap", type=float, default=None)
    audit_p.add_argument("--compare", action="store_true")
    audit_p.add_argument("--json", action="store_true", dest="as_json")
    audit_p.add_argument("--sqlite-out", type=str, default=None)
    audit_p.add_argument("--gate-mode", choices=MODE_NAMES, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning explicit exit codes."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        policy: ForecastPolicy = load_policy(args.policy)
        policy = policy.with_overrides(stockout_cap_ratio=args.stockout_cap)
    except PolicyError as exc:
        print(f"Policy error: {exc}", file=sys.stderr)
        return 3

    report = run_forecast_audit(policy)
    if args.sqlite_out:
        persist_forecast_report(report, args.sqlite_out, run_id="cli-audit")

    if args.as_json:
        payload = {
            "num_skus": report.num_skus,
            "num_weeks": report.num_weeks,
            "stockout_rate_pct": report.stockout_rate_pct,
            "modes": {
                m: {
                    "observed_wmape_pct": s.observed_wmape_pct,
                    "true_wmape_pct": s.true_wmape_pct,
                    "true_bias_pct": s.true_bias_pct,
                    "true_rmse": s.true_rmse,
                    "underforecast_units": s.underforecast_units,
                }
                for m, s in report.summaries.items()
            },
        }
        print(json.dumps(payload, indent=2))
    else:
        print(_format_report(report))

    if args.gate_mode is not None:
        s = report.summaries[args.gate_mode]
        if s.true_wmape_pct > policy.backtest.max_allowed_true_wmape_pct:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
