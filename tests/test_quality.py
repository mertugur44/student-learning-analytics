"""Tests for data quality reporting rules."""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import SparkSession

from src.quality import run_data_quality_checks
from src.schemas import read_all_raw_tables


def test_data_quality_report_counts_duplicates_banked_nulls_and_attribute_variance(
    spark: SparkSession,
    sample_oulad_dir: Path,
) -> None:
    tables = read_all_raw_tables(spark, sample_oulad_dir)
    report_df = run_data_quality_checks(spark, tables)
    report = {(r.table_name, r.check_name): r for r in report_df.collect()}

    # studentVle exact duplicate row is counted with exact click impact and kept by default.
    sv_dup = report[("student_vle", "exact_duplicate_rows")]
    assert sv_dup.affected_rows == 1
    assert sv_dup.total_rows == 8
    assert "Kept by default" in sv_dup.action_taken
    assert "excess_clicks=4 of 30" in sv_dup.details

    # is_banked = 1 rows counted and documented as excluded from first-assessment metrics.
    banked = report[("student_assessment", "banked_assessments")]
    assert banked.affected_rows == 1
    assert banked.total_rows == 5

    # Null counts reported accurately.
    assert report[("student_info", "null_imd_band")].affected_rows == 2
    assert report[("student_assessment", "null_score")].affected_rows == 1
    assert report[("assessments", "null_date")].affected_rows == 2

    # Zero orphans on synthetic dataset.
    assert report[("student_vle", "orphan_vs_vle")].affected_rows == 0
    assert report[("student_vle", "orphan_vs_student_info")].affected_rows == 0

    # Student 101 changes age_band, num_of_prev_attempts, studied_credits across courses.
    assert report[("student_info", "student_attribute_variance_age_band")].affected_rows == 1
    assert report[("student_info", "student_attribute_variance_studied_credits")].affected_rows == 1
    assert report[("student_info", "student_attribute_variance_gender")].affected_rows == 0
