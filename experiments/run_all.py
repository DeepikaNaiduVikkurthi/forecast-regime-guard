"""Run all three deterministic demand forecasting experiments and print a summary."""

from __future__ import annotations

from experiments import (
    exp1_leakage_and_censorship_audit,
    exp2_regime_slice_breakdown,
    exp3_stockout_severity_sweep,
)


def main() -> int:
    e1 = exp1_leakage_and_censorship_audit.run()
    e2 = exp2_regime_slice_breakdown.run()
    e3 = exp3_stockout_severity_sweep.run()

    print("Completed 3 deterministic experiments:")
    print(
        f"  Exp 1 (Audit):    Leaky={e1['modes']['leaky_kfold_eval']['observed_wmape_pct']}% obs | "
        f"Naive={e1['modes']['naive_rolling_censored']['true_wmape_pct']}% true | "
        f"Aware={e1['modes']['censorship_aware_rolling']['true_wmape_pct']}% true"
    )
    print(f"  Exp 2 (Regimes):  {len(e2['regimes'])} operational regimes sliced across 3 modes")
    print(
        f"  Exp 3 (Severity): {len(e3['sweep'])} stockout caps swept "
        f"({e3['sweep'][0]['stockout_rate_pct']}% -> {e3['sweep'][-1]['stockout_rate_pct']}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
