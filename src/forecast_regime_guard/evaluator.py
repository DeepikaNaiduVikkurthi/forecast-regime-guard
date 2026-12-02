"""Rolling-origin backtester comparing leaky K-fold, naive censored, and censorship-aware modes.

Computes both observed-sales WMAPE and true-uncensored-demand WMAPE across
four operational regimes (calm_pre_shift, promo_weeks, post_shift_regime, and
stockout_weeks) so aggregate averages cannot hide leakage or regime collapse.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from forecast_regime_guard.config import ForecastPolicy
from forecast_regime_guard.forecaster import (
    build_feature_vector,
    fit_ridge,
    impute_censored_training_series,
    predict_row,
)
from forecast_regime_guard.simulator import DemandPanel, SkuWeekRow, generate_demand_panel

MODE_NAMES = (
    "leaky_kfold_eval",
    "naive_rolling_censored",
    "censorship_aware_rolling",
)

REGIME_ORDER = (
    "calm_pre_shift",
    "promo_weeks",
    "post_shift_regime",
    "stockout_weeks",
)


@dataclass(frozen=True)
class PredictionRecord:
    """Single out-of-sample forecast prediction paired with observed and true demand."""

    mode_name: str
    sku_id: str
    week_idx: int
    regime: str
    promo_flag: int
    stockout_flag: int
    observed_sales: float
    true_demand: float
    predicted_demand: float


@dataclass(frozen=True)
class RegimeSlice:
    """WMAPE and signed bias for a single operational regime."""

    regime: str
    sku_weeks: int
    observed_wmape_pct: float
    true_wmape_pct: float
    true_bias_pct: float


@dataclass(frozen=True)
class ModeSummary:
    """Aggregated error, bias, lost-sales, and regime-slice summary for one backtest mode."""

    mode_name: str
    sku_weeks: int
    observed_wmape_pct: float
    true_wmape_pct: float
    true_rmse: float
    true_bias_pct: float
    underforecast_units: float
    regimes: dict[str, RegimeSlice]
    predictions: tuple[PredictionRecord, ...]


@dataclass(frozen=True)
class ForecastAuditReport:
    """Complete paired comparison across leaky, naive censored, and censorship-aware modes."""

    policy: ForecastPolicy
    num_skus: int
    num_weeks: int
    total_rows: int
    stockout_rate_pct: float
    summaries: dict[str, ModeSummary]


def _compute_wmape_bias(
    preds: list[PredictionRecord],
) -> tuple[float, float, float, float, float]:
    obs_err = sum(abs(p.observed_sales - p.predicted_demand) for p in preds)
    obs_tot = sum(p.observed_sales for p in preds)
    true_err = sum(abs(p.true_demand - p.predicted_demand) for p in preds)
    true_tot = sum(p.true_demand for p in preds)
    signed = sum(p.predicted_demand - p.true_demand for p in preds)
    under = sum(max(0.0, p.true_demand - p.predicted_demand) for p in preds)
    sq_err = sum((p.true_demand - p.predicted_demand) ** 2 for p in preds)

    obs_wmape = round(100.0 * obs_err / obs_tot, 2) if obs_tot else 0.0
    true_wmape = round(100.0 * true_err / true_tot, 2) if true_tot else 0.0
    bias_pct = round(100.0 * signed / true_tot, 2) if true_tot else 0.0
    rmse = round(math.sqrt(sq_err / len(preds)), 2) if preds else 0.0
    return obs_wmape, true_wmape, bias_pct, rmse, round(under, 1)


def _eval_leaky_kfold(
    rows: tuple[SkuWeekRow, ...],
    policy: ForecastPolicy,
    rng: random.Random,
) -> list[PredictionRecord]:
    """Deliberately flawed shuffled 5-fold CV with centered future-peeking feature."""
    series = [r.observed_sales for r in rows]
    start_w = policy.backtest.min_train_weeks
    indices = list(range(start_w, len(rows)))
    shuffled = indices[:]
    rng.shuffle(shuffled)

    k_folds = 5
    folds: list[list[int]] = [shuffled[i::k_folds] for i in range(k_folds)]
    preds: list[PredictionRecord] = []

    for f_idx in range(k_folds):
        val_set = set(folds[f_idx])
        train_x: list[list[float]] = []
        train_y: list[float] = []
        for w in range(52, len(rows)):
            if w in val_set:
                continue
            train_x.append(build_feature_vector(series, rows, w, include_leaky_future=True))
            train_y.append(series[w])

        weights = fit_ridge(train_x, train_y, alpha=policy.backtest.ridge_alpha)
        for w in sorted(val_set):
            feat = build_feature_vector(series, rows, w, include_leaky_future=True)
            yhat = predict_row(weights, feat)
            r = rows[w]
            preds.append(
                PredictionRecord(
                    mode_name="leaky_kfold_eval",
                    sku_id=r.sku_id,
                    week_idx=w,
                    regime=r.regime,
                    promo_flag=r.promo_flag,
                    stockout_flag=r.stockout_flag,
                    observed_sales=r.observed_sales,
                    true_demand=r.true_demand,
                    predicted_demand=yhat,
                )
            )
    preds.sort(key=lambda p: p.week_idx)
    return preds


def _eval_rolling_origin(
    rows: tuple[SkuWeekRow, ...],
    policy: ForecastPolicy,
    *,
    censorship_aware: bool,
) -> list[PredictionRecord]:
    """Strictly causal expanding-window rolling-origin backtest."""
    mode = "censorship_aware_rolling" if censorship_aware else "naive_rolling_censored"
    min_train = policy.backtest.min_train_weeks
    step = policy.backtest.eval_step_weeks
    n_weeks = len(rows)
    preds: list[PredictionRecord] = []

    for origin in range(min_train, n_weeks, step):
        if censorship_aware:
            train_series = impute_censored_training_series(rows, origin)
        else:
            train_series = [r.observed_sales for r in rows[:origin]]

        train_x = [
            build_feature_vector(train_series, rows, w, include_leaky_future=False)
            for w in range(52, origin)
        ]
        train_y = [train_series[w] for w in range(52, origin)]
        weights = fit_ridge(train_x, train_y, alpha=policy.backtest.ridge_alpha)

        # Roll forward causally across the forecast horizon using own predictions for lags.
        roll_series = list(train_series)
        horizon_end = min(n_weeks, origin + step)
        for w in range(origin, horizon_end):
            feat = build_feature_vector(roll_series, rows, w, include_leaky_future=False)
            yhat = predict_row(weights, feat)
            roll_series.append(yhat)
            r = rows[w]
            preds.append(
                PredictionRecord(
                    mode_name=mode,
                    sku_id=r.sku_id,
                    week_idx=w,
                    regime=r.regime,
                    promo_flag=r.promo_flag,
                    stockout_flag=r.stockout_flag,
                    observed_sales=r.observed_sales,
                    true_demand=r.true_demand,
                    predicted_demand=yhat,
                )
            )
    return preds


def run_forecast_audit(
    policy: ForecastPolicy,
    panel: DemandPanel | None = None,
) -> ForecastAuditReport:
    """Execute all three backtest modes over the seeded multi-SKU panel."""
    policy.validate()
    data = panel if panel is not None else generate_demand_panel(policy.panel, seed=policy.seed)
    rng = random.Random(policy.seed + 555)

    preds_by_mode: dict[str, list[PredictionRecord]] = {m: [] for m in MODE_NAMES}
    for sku_id in data.sku_ids:
        rows = data.by_sku[sku_id]
        preds_by_mode["leaky_kfold_eval"].extend(_eval_leaky_kfold(rows, policy, rng))
        preds_by_mode["naive_rolling_censored"].extend(
            _eval_rolling_origin(rows, policy, censorship_aware=False)
        )
        preds_by_mode["censorship_aware_rolling"].extend(
            _eval_rolling_origin(rows, policy, censorship_aware=True)
        )

    summaries: dict[str, ModeSummary] = {}
    for m in MODE_NAMES:
        plist = preds_by_mode[m]
        obs_w, true_w, bias_p, rmse, under = _compute_wmape_bias(plist)
        regimes: dict[str, RegimeSlice] = {}
        for reg in REGIME_ORDER:
            sub = [p for p in plist if p.regime == reg]
            if sub:
                ro, rt, rb, _, _ = _compute_wmape_bias(sub)
                regimes[reg] = RegimeSlice(
                    regime=reg,
                    sku_weeks=len(sub),
                    observed_wmape_pct=ro,
                    true_wmape_pct=rt,
                    true_bias_pct=rb,
                )
        summaries[m] = ModeSummary(
            mode_name=m,
            sku_weeks=len(plist),
            observed_wmape_pct=obs_w,
            true_wmape_pct=true_w,
            true_rmse=rmse,
            true_bias_pct=bias_p,
            underforecast_units=under,
            regimes=regimes,
            predictions=tuple(plist),
        )

    return ForecastAuditReport(
        policy=policy,
        num_skus=policy.panel.num_skus,
        num_weeks=policy.panel.num_weeks,
        total_rows=data.total_rows,
        stockout_rate_pct=data.stockout_rate_pct,
        summaries=summaries,
    )
