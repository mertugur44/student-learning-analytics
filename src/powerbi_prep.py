"""Persist early-warning outputs, create Power BI views, and export them to CSV."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

from src.load import PostgresConfig

POWERBI_VIEWS: tuple[str, ...] = (
    "v_pbi_dim_course",
    "v_pbi_student_course_overview",
    "v_pbi_cohort_60",
    "v_pbi_resource_usage_60",
    "v_pbi_early_warning_predictions",
    "v_pbi_early_warning_metrics",
)

PREDICTION_COLUMNS: tuple[str, ...] = (
    "code_module",
    "code_presentation",
    "id_student",
    "final_result",
    "is_at_risk",
    "risk_probability",
    "predicted_at_risk",
    "risk_level",
    "outcome_class",
    "in_top20_of_presentation",
    "is_unseen_module_2014",
    "is_returning_student",
    "active_days_28",
    "submitted_assessments_28",
    "missed_due_assessment_28",
    "mean_score_28",
)

METRIC_COLUMNS: tuple[str, ...] = (
    "method",
    "method_label",
    "is_selected_model",
    "slice",
    "is_main_slice",
    "n",
    "n_at_risk",
    "base_rate",
    "threshold",
    "tp",
    "fp",
    "fn",
    "tn",
    "alert_rate",
    "precision_score",
    "recall_score",
    "f1_score",
    "roc_auc",
    "pr_auc",
    "top20_n",
    "top20_true_at_risk",
    "top20_precision",
    "top20_recall",
)


def _connect(config: PostgresConfig) -> psycopg2.extensions.connection:
    return psycopg2.connect(
        host=config.host,
        port=config.port,
        dbname=config.database,
        user=config.user,
        password=config.password,
    )


def _to_python(value: object) -> object:
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _records(df: pd.DataFrame, columns: tuple[str, ...]) -> list[tuple[object, ...]]:
    return [tuple(_to_python(v) for v in row) for row in df[list(columns)].itertuples(index=False)]


def prepare_prediction_frame(predictions: pd.DataFrame) -> pd.DataFrame:
    """Rename model output columns to the early_warning_predictions table layout."""
    out = predictions.rename(columns={"label": "is_at_risk"}).copy()
    return out[list(PREDICTION_COLUMNS)]


def prepare_metric_frame(metrics: pd.DataFrame) -> pd.DataFrame:
    """Rename metric columns to the early_warning_metrics table layout."""
    out = metrics.rename(
        columns={"precision": "precision_score", "recall": "recall_score", "f1": "f1_score"}
    ).copy()
    return out[list(METRIC_COLUMNS)]


def save_early_warning_outputs(
    config: PostgresConfig, predictions: pd.DataFrame, metrics: pd.DataFrame
) -> dict[str, int]:
    """Idempotently replace early-warning tables and return their row counts."""
    pred_df = prepare_prediction_frame(predictions)
    metric_df = prepare_metric_frame(metrics)
    with _connect(config) as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE early_warning_predictions, early_warning_metrics;")
        execute_values(
            cur,
            f"INSERT INTO early_warning_predictions ({', '.join(PREDICTION_COLUMNS)}) VALUES %s",
            _records(pred_df, PREDICTION_COLUMNS),
            page_size=5000,
        )
        execute_values(
            cur,
            f"INSERT INTO early_warning_metrics ({', '.join(METRIC_COLUMNS)}) VALUES %s",
            _records(metric_df, METRIC_COLUMNS),
        )
        cur.execute("SELECT COUNT(*) FROM early_warning_predictions;")
        n_pred = int(cur.fetchone()[0])
        cur.execute("SELECT COUNT(*) FROM early_warning_metrics;")
        n_metric = int(cur.fetchone()[0])
    return {"early_warning_predictions": n_pred, "early_warning_metrics": n_metric}


def sql_select_body(sql_text: str) -> str:
    """Strip comment lines and the trailing semicolon so a query can be wrapped in a view."""
    lines = [ln for ln in sql_text.splitlines() if not ln.strip().startswith("--")]
    return re.sub(r";\s*$", "", "\n".join(lines).strip())


def create_powerbi_views(config: PostgresConfig, sql_dir: Path = Path("sql")) -> None:
    """Create all Power BI views (q2 resource view reuses the Phase 2 SQL verbatim)."""
    views_sql = (sql_dir / "powerbi_views.sql").read_text(encoding="utf-8")
    q2_body = sql_select_body((sql_dir / "q2_resource_usage.sql").read_text(encoding="utf-8"))
    with _connect(config) as conn, conn.cursor() as cur:
        cur.execute(views_sql)
        cur.execute(f"CREATE OR REPLACE VIEW v_pbi_resource_usage_60 AS\n{q2_body};")


def export_views_to_csv(
    config: PostgresConfig, output_dir: Path = Path("data/processed/powerbi")
) -> dict[str, int]:
    """Export every Power BI view to UTF-8 CSV with header; returns row counts per view."""
    output_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with _connect(config) as conn, conn.cursor() as cur:
        for view in POWERBI_VIEWS:
            target = output_dir / f"{view}.csv"
            with target.open("w", encoding="utf-8", newline="") as fh:
                cur.copy_expert(f"COPY (SELECT * FROM {view}) TO STDOUT WITH CSV HEADER", fh)
            cur.execute(f"SELECT COUNT(*) FROM {view};")
            counts[view] = int(cur.fetchone()[0])
    return counts


CONTROL_QUERIES: dict[str, str] = {
    "total_registrations": "SELECT COUNT(*) FROM v_pbi_student_course_overview",
    "unique_students": "SELECT COUNT(DISTINCT id_student) FROM v_pbi_student_course_overview",
    "overall_pass_rate_pct": (
        "SELECT ROUND(100.0 * AVG(is_passed), 2) FROM v_pbi_student_course_overview"
    ),
    "overall_at_risk_pct": (
        "SELECT ROUND(100.0 * AVG(is_at_risk), 2) FROM v_pbi_student_course_overview"
    ),
    "cohort_60_rows": "SELECT COUNT(*) FROM v_pbi_cohort_60",
    "cohort_60_pass_rate_pct": "SELECT ROUND(100.0 * AVG(is_passed), 2) FROM v_pbi_cohort_60",
    "cohort_28_rows": "SELECT SUM(in_cohort_28) FROM v_pbi_student_course_overview",
    "q1_hf_lv_pass_rate_pct": (
        "SELECT ROUND(100.0 * AVG(is_passed), 2) FROM v_pbi_cohort_60 "
        "WHERE behavior_group = 'High Frequency / Low Volume'"
    ),
    "q1_lf_hv_pass_rate_pct": (
        "SELECT ROUND(100.0 * AVG(is_passed), 2) FROM v_pbi_cohort_60 "
        "WHERE behavior_group = 'Low Frequency / High Volume'"
    ),
    "q3_not_submitted_pass_rate_pct": (
        "SELECT ROUND(100.0 * AVG(is_passed), 2) FROM v_pbi_cohort_60 "
        "WHERE first_assessment_status = 'Not Submitted'"
    ),
    "q4_active_forum_pass_rate_pct": (
        "SELECT ROUND(100.0 * AVG(is_passed), 2) FROM v_pbi_cohort_60 "
        "WHERE profile_label = 'Active Forum Learners'"
    ),
    "q4_no_early_activity_rows": (
        "SELECT COUNT(*) FROM v_pbi_cohort_60 WHERE profile_label = 'No Early Activity'"
    ),
    "ew_test_rows": "SELECT COUNT(*) FROM v_pbi_early_warning_predictions",
    "ew_test_at_risk_pct": (
        "SELECT ROUND(100.0 * AVG(is_at_risk), 2) FROM v_pbi_early_warning_predictions"
    ),
    "ew_high_risk_rows": (
        "SELECT COUNT(*) FROM v_pbi_early_warning_predictions WHERE risk_level = 'High'"
    ),
    "ew_high_risk_true_pct": (
        "SELECT ROUND(100.0 * AVG(is_at_risk), 2) FROM v_pbi_early_warning_predictions "
        "WHERE risk_level = 'High'"
    ),
    "ew_top20_rows": (
        "SELECT COUNT(*) FROM v_pbi_early_warning_predictions WHERE in_top20_of_presentation"
    ),
    "ew_top20_true_pct": (
        "SELECT ROUND(100.0 * AVG(is_at_risk), 2) FROM v_pbi_early_warning_predictions "
        "WHERE in_top20_of_presentation"
    ),
    "ew_alert_precision_pct": (
        "SELECT ROUND(100.0 * AVG(is_at_risk), 2) FROM v_pbi_early_warning_predictions "
        "WHERE predicted_at_risk = 1"
    ),
    "ew_alert_recall_pct": (
        "SELECT ROUND(100.0 * AVG(predicted_at_risk), 2) FROM v_pbi_early_warning_predictions "
        "WHERE is_at_risk = 1"
    ),
}


def fetch_control_values(config: PostgresConfig) -> dict[str, float]:
    """SQL control values used to check Power BI DAX measures."""
    out: dict[str, float] = {}
    with _connect(config) as conn, conn.cursor() as cur:
        for name, query in CONTROL_QUERIES.items():
            cur.execute(query)
            out[name] = float(cur.fetchone()[0])
    return out
