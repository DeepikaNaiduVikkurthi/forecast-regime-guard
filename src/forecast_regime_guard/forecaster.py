"""Zero-dependency closed-form Ridge seasonal forecaster and censorship imputation.

Solves (X^T X + alpha I) w = X^T y via partial-pivoting Gaussian elimination in
pure Python so backtests remain bit-identical across Python versions without
requiring external BLAS or scikit-learn wheels.
"""

from __future__ import annotations

import math

from forecast_regime_guard.simulator import SkuWeekRow


def solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve dense linear system A x = b using Gaussian elimination with partial pivoting."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) < 1e-12:
            raise ValueError("singular matrix in ridge solver")
        mat[col], mat[pivot] = mat[pivot], mat[col]

        piv_val = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= piv_val

        for r in range(n):
            if r != col and mat[r][col] != 0.0:
                factor = mat[r][col]
                for j in range(col, n + 1):
                    mat[r][j] -= factor * mat[col][j]

    return [mat[i][n] for i in range(n)]


def fit_ridge(
    features: list[list[float]],
    targets: list[float],
    alpha: float,
) -> list[float]:
    """Fit closed-form Ridge regression without penalizing the intercept column 0."""
    p = len(features[0])
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p

    for row, y in zip(features, targets):
        for i in range(p):
            xi = row[i]
            xty[i] += xi * y
            for j in range(i, p):
                xtx[i][j] += xi * row[j]

    for i in range(p):
        for j in range(i):
            xtx[i][j] = xtx[j][i]
        if i > 0:
            xtx[i][i] += alpha

    return solve_linear_system(xtx, xty)


def predict_row(weights: list[float], row: list[float]) -> float:
    """Compute non-negative linear prediction."""
    val = sum(w * x for w, x in zip(weights, row))
    return max(1.0, round(val, 2))


def impute_censored_training_series(rows: tuple[SkuWeekRow, ...], up_to_week: int) -> list[float]:
    """Causally impute stockout-censored weeks up to up_to_week without future leakage.

    Uses only historical uncensored weeks (< up_to_week) to estimate promo and
    seasonal uplift ratios, lifting stockout-capped sales toward uncensored demand.
    """
    hist = rows[:up_to_week]
    uncensored_base = [
        r.observed_sales for r in hist if r.stockout_flag == 0 and r.promo_flag == 0
    ]
    uncensored_promo = [
        r.observed_sales for r in hist if r.stockout_flag == 0 and r.promo_flag == 1
    ]

    base_mean = sum(uncensored_base) / len(uncensored_base) if uncensored_base else 100.0
    promo_ratio = (
        (sum(uncensored_promo) / len(uncensored_promo)) / base_mean
        if uncensored_promo and base_mean > 0.0
        else 1.32
    )
    promo_ratio = max(1.15, min(1.60, promo_ratio))

    repaired: list[float] = []
    for idx, r in enumerate(hist):
        if r.stockout_flag == 0:
            repaired.append(r.observed_sales)
            continue
        # Estimate uncensored demand using recent uncensored neighbor + promo/seasonal uplift.
        recent_clean = [
            repaired[j] for j in range(max(0, idx - 6), idx) if hist[j].stockout_flag == 0
        ]
        anchor = sum(recent_clean) / len(recent_clean) if recent_clean else base_mean
        uplift = promo_ratio if r.promo_flag == 1 else 1.24
        est = max(r.observed_sales * 1.18, anchor * uplift)
        repaired.append(round(est, 2))
    return repaired


def build_feature_vector(
    series: list[float],
    rows: tuple[SkuWeekRow, ...],
    week_idx: int,
    *,
    include_leaky_future: bool = False,
) -> list[float]:
    """Build Prophet-style Fourier harmonics + causal lags (plus optional leaky centered mean)."""
    angle = 2.0 * math.pi * (week_idx % 52) / 52.0
    lag1 = series[week_idx - 1]
    lag4 = series[week_idx - 4]
    lag52 = series[week_idx - 52]
    promo = float(rows[week_idx].promo_flag)

    vec = [
        1.0,
        float(week_idx) / 100.0,
        math.sin(angle),
        math.cos(angle),
        math.sin(2.0 * angle),
        math.cos(2.0 * angle),
        promo,
        lag1 / 100.0,
        lag4 / 100.0,
        lag52 / 100.0,
    ]
    if include_leaky_future:
        # Deliberate target leakage: centered 3-week rolling mean peeking into t and t+1.
        lo = max(0, week_idx - 1)
        hi = min(len(series), week_idx + 2)
        centered = sum(series[lo:hi]) / (hi - lo)
        vec.append(centered / 100.0)
    return vec
