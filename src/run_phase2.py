"""End-to-end Phase 2 analysis, SQL-Spark verification, Spark ML clustering, and plotting."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.analysis import (
    CUTOFF_DAY,
    compute_q1_analysis,
    compute_q2_analysis,
    compute_q3_analysis,
    fetch_cohort_frames_from_postgres,
    load_first_assessment_due_dates,
    verify_sql_vs_spark,
)
from src.clustering import (
    build_clustering_features,
    run_kmeans_profiling,
    save_student_profiles,
)
from src.load import PostgresConfig
from src.plots import (
    plot_q1_consistency_vs_volume,
    plot_q2_resource_usage,
    plot_q3_assessment_behavior,
    plot_q4_student_profiles,
)
from src.spark_session import create_spark_session

DEFAULT_STAR_DIR = Path("data/processed/star")
DEFAULT_CLEAN_DIR = Path("data/processed/clean")
DEFAULT_SQL_DIR = Path("sql")
DEFAULT_FIGURES_DIR = Path("docs/figures")
DEFAULT_RESULTS_JSON = Path("data/processed/phase2_results.json")


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "to_dict"):
        return obj.to_dict(orient="records")
    return str(obj)


def run_phase2(
    star_dir: Path = DEFAULT_STAR_DIR,
    clean_dir: Path = DEFAULT_CLEAN_DIR,
    sql_dir: Path = DEFAULT_SQL_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    results_json_path: Path = DEFAULT_RESULTS_JSON,
    profile_labels: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Run all Phase 2 SQL checks, hypothesis tests, K-Means profiling, and figure exports."""
    started = time.perf_counter()
    config = PostgresConfig.from_env()
    spark = create_spark_session(app_name="student-learning-analytics-phase2")

    try:
        # 1. Cross-validate PostgreSQL queries against independent PySpark summaries.
        t0 = time.perf_counter()
        verification = verify_sql_vs_spark(
            spark=spark,
            config=config,
            star_dir=star_dir,
            sql_dir=sql_dir,
            cutoff_day=CUTOFF_DAY,
        )
        t_verify = round(time.perf_counter() - t0, 2)

        # 2. Fetch row-level cohort frames from PostgreSQL and first assessment due dates.
        frames = fetch_cohort_frames_from_postgres(config=config, cutoff_day=CUTOFF_DAY)
        due_dates = load_first_assessment_due_dates(
            spark=spark,
            clean_assessments_dir=clean_dir / "assessments",
        )

        # 3. Statistical hypothesis tests & sensitivity checks (Q1, Q2, Q3).
        q1 = compute_q1_analysis(frames["cohort_base"])
        q2 = compute_q2_analysis(frames["q2_panel"])
        q3 = compute_q3_analysis(frames["cohort_base"], first_due_dates_df=due_dates)

        # 4. Spark ML within-course standardized K-Means profiling (Q4).
        t_k0 = time.perf_counter()
        fsc = spark.read.parquet(str(star_dir / "fact_student_course"))
        fda = spark.read.parquet(str(star_dir / "fact_daily_activity"))
        dat = spark.read.parquet(str(star_dir / "dim_activity_type"))
        features_df = build_clustering_features(fsc, fda, dat, cutoff_day=CUTOFF_DAY)
        q4 = run_kmeans_profiling(features_df=features_df, profile_labels=profile_labels)
        loaded_profiles = save_student_profiles(
            student_profiles_df=q4["student_profiles_df"],
            config=config,
            parquet_path=star_dir / "student_profiles",
        )
        t_kmeans = round(time.perf_counter() - t_k0, 2)

        # 5. Export figures for Q1-Q4.
        figures_dir.mkdir(parents=True, exist_ok=True)
        fig_paths = {
            "q1": str(
                plot_q1_consistency_vs_volume(
                    summary_all=q1["summary_all"],
                    test_all=q1["test_all"],
                    cmh_all=q1["cmh_all"],
                    output_path=figures_dir / "q1_consistency_vs_volume.png",
                )
            ),
            "q2": str(
                plot_q2_resource_usage(
                    q2_results_all=q2["results_all"],
                    output_path=figures_dir / "q2_resource_usage.png",
                )
            ),
            "q3": str(
                plot_q3_assessment_behavior(
                    q3_all=q3["all"],
                    output_path=figures_dir / "q3_assessment_behavior.png",
                )
            ),
            "q4": str(
                plot_q4_student_profiles(
                    profile_summary=q4["profile_summary"],
                    eval_pd=q4["eval_pd"],
                    selected_features=q4["selected_features"],
                    best_silhouette=q4["best_silhouette"],
                    output_path=figures_dir / "q4_student_profiles.png",
                )
            ),
        }

        elapsed = round(time.perf_counter() - started, 2)
        summary = {
            "elapsed_seconds": elapsed,
            "sql_spark_verify_seconds": t_verify,
            "kmeans_and_load_seconds": t_kmeans,
            "sql_vs_spark_all_matched": verification["all_matched"],
            "cohort_summary": verification["sql_cohort"].to_dict(orient="records"),
            "q1": {
                "summary_all": q1["summary_all"].to_dict(orient="records"),
                "test_all": q1["test_all"],
                "cmh_all": q1["cmh_all"],
                "summary_single": q1["summary_single"].to_dict(orient="records"),
                "test_single": q1["test_single"],
                "cmh_single": q1["cmh_single"],
            },
            "q2": {
                "results_all": q2["results_all"].to_dict(orient="records"),
                "results_single": q2["results_single"].to_dict(orient="records"),
            },
            "q3": {
                "due_after_cutoff_courses": q3["due_after_cutoff_courses"],
                "due_after_cutoff_affected_rows": q3["due_after_cutoff_affected_rows"],
                "due_after_cutoff_affected_submitted": q3["due_after_cutoff_affected_submitted"],
                "all": {
                    k: (v.to_dict(orient="records") if hasattr(v, "to_dict") else v)
                    for k, v in q3["all"].items()
                },
                "excluding_due_after_60": {
                    k: (v.to_dict(orient="records") if hasattr(v, "to_dict") else v)
                    for k, v in q3["excluding_due_after_60"].items()
                },
                "single_student": {
                    k: (v.to_dict(orient="records") if hasattr(v, "to_dict") else v)
                    for k, v in q3["single_student"].items()
                },
            },
            "q4": {
                "selected_features": q4["selected_features"],
                "k_metrics": q4["k_metrics"].to_dict(orient="records"),
                "best_k": q4["best_k"],
                "best_silhouette": q4["best_silhouette"],
                "loaded_student_profiles_rows": loaded_profiles,
                "profile_summary": q4["profile_summary"].to_dict(orient="records"),
                "course_concentration": q4["course_concentration"].to_dict(orient="records"),
                "module_distribution_pct": q4["module_distribution_pct"]
                .reset_index()
                .to_dict(orient="records"),
                "baseline_module_pct": q4["baseline_module_pct"].to_dict(),
                "cluster_module_assoc": q4["cluster_module_assoc"],
                "cluster_pres_assoc": q4["cluster_pres_assoc"],
                "outcome_binary_active": q4["outcome_binary_active"],
                "outcome_4class_active": q4["outcome_4class_active"],
                "outcome_binary_full": q4["outcome_binary_full"],
                "outcome_binary_single": q4["outcome_binary_single"],
            },
            "figures": fig_paths,
        }

        results_json_path.parent.mkdir(parents=True, exist_ok=True)
        results_json_path.write_text(
            json.dumps(summary, indent=2, default=_json_default),
            encoding="utf-8",
        )
        return summary
    finally:
        spark.stop()


def main() -> None:
    result = run_phase2()
    print(json.dumps(result, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
