"""Policy schema, JSON loading, and boundary validation for demand forecasting audits.

Keeps SKU panel sizing, regime-shift week, inventory stockout cap ratio, and
rolling-origin backtest settings in config/default_policy.json.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


class PolicyError(ValueError):
    """Raised when a forecast audit policy violates an architectural invariant."""


@dataclass(frozen=True)
class PanelConfig:
    """Multi-SKU weekly demand panel and inventory-censorship parameters."""

    num_skus: int = 24
    num_weeks: int = 156
    regime_shift_week: int = 104
    regime_lift_pct: float = 0.28
    stockout_cap_ratio: float = 0.88


@dataclass(frozen=True)
class BacktestConfig:
    """Expanding-window backtest horizon, ridge penalty, and WMAPE gate."""

    min_train_weeks: int = 60
    eval_step_weeks: int = 12
    ridge_alpha: float = 1.5
    max_allowed_true_wmape_pct: float = 14.0


@dataclass(frozen=True)
class ForecastPolicy:
    """Complete validated configuration for a forecast regime and leakage audit."""

    seed: int = 42
    panel: PanelConfig = PanelConfig()
    backtest: BacktestConfig = BacktestConfig()

    def validate(self) -> None:
        """Verify all panel and backtest constraints before simulation starts."""
        if self.seed < 0:
            raise PolicyError("seed must be non-negative")
        p = self.panel
        if p.num_skus < 2 or p.num_skus > 500:
            raise PolicyError("num_skus must be between 2 and 500")
        if p.num_weeks < 80:
            raise PolicyError("num_weeks must be at least 80")
        if not (54 <= p.regime_shift_week < p.num_weeks - 8):
            raise PolicyError("regime_shift_week must be in [54, num_weeks - 8)")
        if not (-0.5 <= p.regime_lift_pct <= 2.0):
            raise PolicyError("regime_lift_pct must be in [-0.5, 2.0]")
        if not (0.50 <= p.stockout_cap_ratio <= 2.0):
            raise PolicyError("stockout_cap_ratio must be in [0.50, 2.0]")

        b = self.backtest
        if b.min_train_weeks < 54 or b.min_train_weeks >= p.num_weeks - 8:
            raise PolicyError("min_train_weeks must be in [54, num_weeks - 8)")
        if b.eval_step_weeks < 1 or b.eval_step_weeks > 26:
            raise PolicyError("eval_step_weeks must be between 1 and 26")
        if b.ridge_alpha <= 0.0:
            raise PolicyError("ridge_alpha must be strictly positive")
        if not (1.0 <= b.max_allowed_true_wmape_pct <= 100.0):
            raise PolicyError("max_allowed_true_wmape_pct must be in [1.0, 100.0]")

    def with_overrides(
        self,
        *,
        stockout_cap_ratio: float | None = None,
        regime_lift_pct: float | None = None,
        ridge_alpha: float | None = None,
    ) -> ForecastPolicy:
        """Return a validated copy with selected fields replaced."""
        new_panel = replace(
            self.panel,
            stockout_cap_ratio=(
                stockout_cap_ratio
                if stockout_cap_ratio is not None
                else self.panel.stockout_cap_ratio
            ),
            regime_lift_pct=(
                regime_lift_pct
                if regime_lift_pct is not None
                else self.panel.regime_lift_pct
            ),
        )
        new_bt = replace(
            self.backtest,
            ridge_alpha=ridge_alpha if ridge_alpha is not None else self.backtest.ridge_alpha,
        )
        updated = replace(self, panel=new_panel, backtest=new_bt)
        updated.validate()
        return updated


def _require_dict(raw: dict[str, Any], key: str) -> dict[str, Any]:
    val = raw.get(key, {})
    if not isinstance(val, dict):
        raise PolicyError(f"policy section '{key}' must be a JSON object")
    return val


def load_policy(path: str | Path) -> ForecastPolicy:
    """Load and validate a ForecastPolicy from a JSON file."""
    p = Path(path)
    if not p.is_file():
        raise PolicyError(f"policy file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PolicyError(f"invalid JSON in policy file: {exc}") from exc
    if not isinstance(raw, dict):
        raise PolicyError("policy root must be a JSON object")

    try:
        policy = ForecastPolicy(
            seed=int(raw.get("seed", 42)),
            panel=PanelConfig(**_require_dict(raw, "panel")),
            backtest=BacktestConfig(**_require_dict(raw, "backtest")),
        )
    except TypeError as exc:
        raise PolicyError(f"unexpected field in policy JSON: {exc}") from exc

    policy.validate()
    return policy
