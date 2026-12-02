"""Rolling-origin demand forecasting audit for leakage, regime shifts, and stockout censorship."""

from forecast_regime_guard.config import ForecastPolicy, PolicyError, load_policy
from forecast_regime_guard.evaluator import (
    MODE_NAMES,
    ForecastAuditReport,
    ModeSummary,
    run_forecast_audit,
)

__version__ = "1.0.0"

__all__ = [
    "ForecastAuditReport",
    "ForecastPolicy",
    "MODE_NAMES",
    "ModeSummary",
    "PolicyError",
    "__version__",
    "load_policy",
    "run_forecast_audit",
]
