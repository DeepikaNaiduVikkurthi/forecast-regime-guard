"""Deterministic 36-month multi-SKU demand, promotion, regime-shift, and stockout simulator.

Generates weekly true uncensored demand paired with inventory-capped observed
sales so rolling-origin backtests can measure the exact gap between observed
sales error and true uncensored demand error under stockouts and regime shifts.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from forecast_regime_guard.config import PanelConfig


@dataclass(frozen=True)
class SkuWeekRow:
    """Single SKU-week demand and inventory observation."""

    sku_id: str
    week_idx: int
    promo_flag: int
    is_post_shift: bool
    regime: str
    true_demand: float
    on_hand_units: float
    observed_sales: float
    stockout_flag: int


@dataclass(frozen=True)
class DemandPanel:
    """Complete multi-SKU panel grouped by SKU ID in chronological order."""

    sku_ids: tuple[str, ...]
    by_sku: dict[str, tuple[SkuWeekRow, ...]]
    total_rows: int
    stockout_rows: int
    stockout_rate_pct: float


def generate_demand_panel(config: PanelConfig, seed: int = 42) -> DemandPanel:
    """Generate a deterministic multi-SKU weekly demand panel with stockouts and regime shift."""
    rng = random.Random(seed)
    sku_ids: list[str] = []
    by_sku: dict[str, tuple[SkuWeekRow, ...]] = {}
    total_rows = 0
    stockout_rows = 0

    for s_idx in range(config.num_skus):
        sku_id = f"SKU-{s_idx + 1:03d}"
        sku_ids.append(sku_id)
        base_level = rng.uniform(120.0, 420.0)
        trend_per_week = rng.uniform(0.15, 0.55)
        seas_amp = rng.uniform(0.18, 0.34)
        promo_lift = rng.uniform(0.26, 0.44)
        phase = rng.uniform(0.0, 2.0 * math.pi)

        rows: list[SkuWeekRow] = []
        for w in range(config.num_weeks):
            # Annual + semiannual seasonal wave.
            angle = 2.0 * math.pi * (w % 52) / 52.0
            seasonal = 1.0 + seas_amp * math.sin(angle + phase) + 0.08 * math.cos(2.0 * angle)
            promo = 1 if ((w + s_idx * 3) % 13 == 0 or (w % 52 in (46, 47))) else 0
            post_shift = w >= config.regime_shift_week

            level = base_level + trend_per_week * w
            if post_shift:
                level *= 1.0 + config.regime_lift_pct

            expected = level * seasonal * (1.0 + promo * promo_lift)
            noise = rng.gauss(1.0, 0.06)
            true_dem = max(10.0, round(expected * noise, 2))

            # Inventory replenishment lags peaks and promos, causing stockout censorship.
            cap_base = (base_level + trend_per_week * w) * (1.0 + 0.12 * math.sin(angle + phase))
            if post_shift:
                cap_base *= 1.0 + 0.5 * config.regime_lift_pct
            on_hand = max(10.0, round(cap_base * config.stockout_cap_ratio * 1.32, 2))

            if true_dem > on_hand:
                obs = on_hand
                stockout = 1
                stockout_rows += 1
            else:
                obs = true_dem
                stockout = 0

            if stockout:
                regime = "stockout_weeks"
            elif post_shift:
                regime = "post_shift_regime"
            elif promo:
                regime = "promo_weeks"
            else:
                regime = "calm_pre_shift"

            rows.append(
                SkuWeekRow(
                    sku_id=sku_id,
                    week_idx=w,
                    promo_flag=promo,
                    is_post_shift=post_shift,
                    regime=regime,
                    true_demand=true_dem,
                    on_hand_units=on_hand,
                    observed_sales=obs,
                    stockout_flag=stockout,
                )
            )
            total_rows += 1

        by_sku[sku_id] = tuple(rows)

    rate = round(100.0 * stockout_rows / total_rows, 2) if total_rows else 0.0
    return DemandPanel(
        sku_ids=tuple(sku_ids),
        by_sku=by_sku,
        total_rows=total_rows,
        stockout_rows=stockout_rows,
        stockout_rate_pct=rate,
    )
