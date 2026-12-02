"""SQLite persistence layer applying sql/schema.sql and sql/forecast_views.sql."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from forecast_regime_guard.evaluator import ForecastAuditReport

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_SCHEMA = _REPO_ROOT / "sql" / "schema.sql"
_DEFAULT_VIEWS = _REPO_ROOT / "sql" / "forecast_views.sql"


def persist_forecast_report(
    report: ForecastAuditReport,
    db_path: str | Path,
    run_id: str = "run-default",
    *,
    schema_path: Path = _DEFAULT_SCHEMA,
    views_path: Path = _DEFAULT_VIEWS,
) -> Path:
    """Persist ForecastAuditReport predictions into SQLite and create analytical views."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target))
    try:
        conn.executescript(schema_path.read_text(encoding="utf-8"))
        conn.executescript(views_path.read_text(encoding="utf-8"))

        created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        p = report.policy.panel
        conn.execute("DELETE FROM forecast_predictions WHERE run_id = ?", (run_id,))
        conn.execute("DELETE FROM forecast_runs WHERE run_id = ?", (run_id,))
        conn.execute(
            """
            INSERT INTO forecast_runs (
                run_id, created_utc, seed, num_skus, num_weeks,
                regime_shift_week, stockout_cap_ratio
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                created_utc,
                report.policy.seed,
                report.num_skus,
                report.num_weeks,
                p.regime_shift_week,
                p.stockout_cap_ratio,
            ),
        )
        rows = [
            (
                run_id,
                pred.mode_name,
                pred.sku_id,
                pred.week_idx,
                pred.regime,
                pred.promo_flag,
                pred.stockout_flag,
                pred.observed_sales,
                pred.true_demand,
                pred.predicted_demand,
            )
            for summary in report.summaries.values()
            for pred in summary.predictions
        ]
        conn.executemany(
            """
            INSERT INTO forecast_predictions (
                run_id, mode_name, sku_id, week_idx, regime, promo_flag,
                stockout_flag, observed_sales, true_demand, predicted_demand
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    finally:
        conn.close()
    return target


def query_mode_wmape(db_path: str | Path, run_id: str) -> list[dict[str, Any]]:
    """Read aggregated observed-vs-true WMAPE rows from SQL view v_mode_wmape_summary."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT mode_name, sku_weeks, observed_wmape_pct, true_wmape_pct, true_bias_pct
            FROM v_mode_wmape_summary
            WHERE run_id = ?
            ORDER BY mode_name ASC
            """,
            (run_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
