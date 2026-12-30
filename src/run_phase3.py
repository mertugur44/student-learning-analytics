"""End-to-end Phase 3: day-28 early-warning model, PostgreSQL outputs, Power BI views and CSVs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from pyspark.sql import functions as F

from src.early_warning import (
    EW_CUTOFF_DAY,
    attach_labels,
    build_cohort_28,
    build_features_28,
    run_early_warning,
)
from src.load import PostgresConfig, apply_schema
from src.plots import plot_q5_early_warning
from src.powerbi_prep import (
    create_powerbi_views,
    export_views_to_csv,
    fetch_control_values,
    save_early_warning_outputs,
)
from src.spark_session import create_spark_session

DEFAULT_STAR_DIR = Path("data/processed/star")
DEFAULT_CLEAN_DIR = Path("data/processed/clean")
DEFAULT_POWERBI_DIR = Path("data/processed/powerbi")
DEFAULT_RESULTS_JSON = Path("data/processed/phase3_results.json")
DEFAULT_FIGURE = Path("docs/figures/q5_early_warning.png")


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "to_dict"):
        return obj.to_dict(orient="records")
    return str(obj)


def run_phase3(
    star_dir: Path = DEFAULT_STAR_DIR,
    clean_dir: Path = DEFAULT_CLEAN_DIR,
    powerbi_dir: Path = DEFAULT_POWERBI_DIR,
    results_json_path: Path = DEFAULT_RESULTS_JSON,
    figure_path: Path = DEFAULT_FIGURE,
) -> dict[str, Any]:
    started = time.perf_counter()
    config = PostgresConfig.from_env()
    spark = create_spark_session(app_name="student-learning-analytics-phase3")
    spark.sparkContext.setLogLevel("WARN")
    try:
        student_info = spark.read.parquet(str(clean_dir / "student_info"))
        registration = spark.read.parquet(str(clean_dir / "student_registration"))
        assessments = spark.read.parquet(str(clean_dir / "assessments"))
        student_assessment = spark.read.parquet(str(clean_dir / "student_assessment"))
        fda = spark.read.parquet(str(star_dir / "fact_daily_activity"))
        dat = spark.read.parquet(str(star_dir / "dim_activity_type"))

        cohort = build_cohort_28(student_info, registration, cutoff_day=EW_CUTOFF_DAY).cache()
        cohort_counts = {
            r["cohort_status"]: int(r["count"])
            for r in cohort.groupBy("cohort_status").count().collect()
        }
        features = build_features_28(
            cohort, assessments, student_assessment, fda, dat, cutoff_day=EW_CUTOFF_DAY
        )
        dataset = attach_labels(features, student_info)
        split_counts = {
            f"{r['code_presentation']}": {"n": int(r["n"]), "at_risk": int(r["at_risk"])}
            for r in dataset.groupBy("code_presentation")
            .agg(F.count("*").alias("n"), F.sum("label").alias("at_risk"))
            .collect()
        }

        t0 = time.perf_counter()
        result = run_early_warning(dataset)
        t_model = round(time.perf_counter() - t0, 2)

        apply_schema(config)
        loaded = save_early_warning_outputs(config, result["predictions"], result["metrics"])
        create_powerbi_views(config)
        view_counts = export_views_to_csv(config, powerbi_dir)
        controls = fetch_control_values(config)
        figure = plot_q5_early_warning(result["metrics"], result["selected_model"], figure_path)

        summary = {
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "model_seconds": t_model,
            "cohort_counts": cohort_counts,
            "presentation_counts": split_counts,
            **{k: v for k, v in result.items() if k not in ("metrics", "predictions")},
            "metrics": result["metrics"].to_dict(orient="records"),
            "loaded_tables": loaded,
            "powerbi_view_rows": view_counts,
            "control_values": controls,
            "figure": str(figure),
        }
        results_json_path.parent.mkdir(parents=True, exist_ok=True)
        results_json_path.write_text(
            json.dumps(summary, indent=2, default=_json_default), encoding="utf-8"
        )
        return summary
    finally:
        spark.stop()


def main() -> None:
    print(json.dumps(run_phase3(), indent=2, default=_json_default))


if __name__ == "__main__":
    main()
