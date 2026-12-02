"""Validation-before-import adapters for optional XGBoost and Prophet backends.

All feature shapes and horizon inputs are validated BEFORE importing optional
xgboost or prophet libraries so minimal no-extras CI jobs fail fast with
AdapterValidationError instead of ModuleNotFoundError.
"""

from __future__ import annotations

from typing import Any


class AdapterValidationError(ValueError):
    """Raised when an optional forecasting adapter receives invalid inputs."""


def fit_xgboost_forecaster(
    features: list[list[float]],
    targets: list[float],
    *,
    max_depth: int = 4,
    n_estimators: int = 100,
) -> Any:
    """Validate matrix dimensions and hyperparameters BEFORE importing xgboost."""
    if not features or not targets:
        raise AdapterValidationError("features and targets must be non-empty")
    if len(features) != len(targets):
        raise AdapterValidationError("features and targets must have identical length")
    width = len(features[0])
    if width < 1 or any(len(row) != width for row in features):
        raise AdapterValidationError("all feature rows must share positive equal width")
    if max_depth < 1 or max_depth > 16:
        raise AdapterValidationError("max_depth must be between 1 and 16")
    if n_estimators < 10 or n_estimators > 2000:
        raise AdapterValidationError("n_estimators must be between 10 and 2000")

    import xgboost as xgb  # type: ignore[import-not-found]

    model = xgb.XGBRegressor(
        max_depth=max_depth,
        n_estimators=n_estimators,
        learning_rate=0.05,
        random_state=42,
    )
    model.fit(features, targets)
    return model


def fit_prophet_forecaster(
    ds_values: list[str],
    y_values: list[float],
    *,
    seasonality_mode: str = "multiplicative",
) -> Any:
    """Validate time-series inputs BEFORE importing optional prophet backend."""
    if not ds_values or not y_values:
        raise AdapterValidationError("ds_values and y_values must be non-empty")
    if len(ds_values) != len(y_values):
        raise AdapterValidationError("ds_values and y_values must have identical length")
    if len(ds_values) < 12:
        raise AdapterValidationError("Prophet requires at least 12 historical periods")
    if seasonality_mode not in ("additive", "multiplicative"):
        raise AdapterValidationError("seasonality_mode must be 'additive' or 'multiplicative'")

    from prophet import Prophet  # type: ignore[import-not-found]

    model = Prophet(seasonality_mode=seasonality_mode)
    model.fit({"ds": ds_values, "y": y_values})
    return model
