"""Tests for star-schema transformations, feature calculations, and Parquet idempotency."""

from __future__ import annotations

from pathlib import Path

import pytest
from pyspark.sql import SparkSession

from src.schemas import STUDENT_INFO_SCHEMA, read_all_raw_tables
from src.transform import (
    MAJOR_ACTIVITY_TYPES,
    build_dim_student,
    build_star_schema,
    write_parquet_datasets,
)


def test_star_schema_hand_calculated_features_and_row_conservation(
    spark: SparkSession,
    sample_oulad_dir: Path,
) -> None:
    tables = read_all_raw_tables(spark, sample_oulad_dir)
    star = build_star_schema(tables)

    # dim_student: 3 unique students with invariant attributes only.
    dim_student = star["dim_student"]
    assert dim_student.count() == 3
    assert set(dim_student.columns) == {
        "id_student",
        "gender",
        "region",
        "highest_education",
        "imd_band",
        "disability",
    }

    # fact_student_course: exact row count match with studentInfo (4 == 4), no fan-out or drop.
    fsc = star["fact_student_course"]
    assert fsc.count() == tables["student_info"].count() == 4
    rows = {(r.code_module, r.code_presentation, r.id_student): r for r in fsc.collect()}

    # Student 101 in AAA 2013J: active on days -2, 0, 1, 6 -> active_days=4, max_inactivity_gap=4.
    r101_a = rows[("AAA", "2013J", 101)]
    assert r101_a.age_band == "0-35"
    assert r101_a.studied_credits == 60
    assert r101_a.active_days == 4
    assert r101_a.total_clicks == 15
    assert r101_a.distinct_sites_used == 4
    assert r101_a.distinct_activity_types_used == 3
    assert r101_a.first_activity_day == -2
    assert r101_a.last_activity_day == 6
    assert r101_a.max_inactivity_gap == 4
    assert r101_a.clicks_oucontent == 10
    assert r101_a.clicks_forumng == 4
    assert r101_a.clicks_other == 1
    assert r101_a.first_assessment_submitted is True
    assert r101_a.first_assessment_banked is False
    assert r101_a.first_assessment_score == 82.0
    assert r101_a.first_assessment_late is True
    assert r101_a.first_assessment_days_late == 2
    assert r101_a.submitted_assessments_count == 2
    assert r101_a.has_submitted_assessment is True
    assert r101_a.late_submissions_count == 1
    assert r101_a.has_late_submission is True
    assert r101_a.banked_assessments_count == 0

    # Student 101 in BBB 2014B: 1 active day -> max_inactivity_gap=None; on-time first assessment.
    r101_b = rows[("BBB", "2014B", 101)]
    assert r101_b.age_band == "35-55"
    assert r101_b.num_of_prev_attempts == 1
    assert r101_b.studied_credits == 120
    assert r101_b.active_days == 1
    assert r101_b.total_clicks == 7
    assert r101_b.clicks_quiz == 7
    assert r101_b.max_inactivity_gap is None
    assert r101_b.first_assessment_submitted is True
    assert r101_b.first_assessment_score == 95.0
    assert r101_b.first_assessment_late is False
    assert r101_b.first_assessment_days_late == 0

    # Student 102 in AAA 2013J: ZERO VLE activity & NO submissions.
    r102 = rows[("AAA", "2013J", 102)]
    assert r102.active_days == 0
    assert r102.total_clicks == 0
    assert r102.max_inactivity_gap is None
    assert r102.first_assessment_submitted is False
    assert r102.first_assessment_banked is False
    assert r102.first_assessment_score is None  # Never imputed to 0!
    assert r102.first_assessment_late is None
    assert r102.submitted_assessments_count == 0
    assert r102.has_submitted_assessment is False
    assert r102.has_late_submission is False

    # Student 103 in AAA 2013J: exact dup studentVle kept (4+4=8 clicks); banked first TMA excluded.
    r103 = rows[("AAA", "2013J", 103)]
    assert r103.active_days == 1
    assert r103.total_clicks == 8
    assert r103.max_inactivity_gap is None
    assert r103.banked_assessments_count == 1
    assert r103.first_assessment_submitted is False  # Banked 1001 excluded from non-banked!
    assert r103.first_assessment_banked is True  # Explicitly tracked as banked!
    assert r103.first_assessment_score is None
    assert r103.first_assessment_late is None
    assert r103.submitted_assessments_count == 1  # Only non-banked TMA 1002
    assert r103.has_submitted_assessment is True
    assert r103.late_submissions_count == 1
    assert r103.has_late_submission is True

    # Invariant: resource-type click breakdown always sums to total_clicks.
    for row in rows.values():
        click_sum = (
            sum(getattr(row, f"clicks_{name}") for name in MAJOR_ACTIVITY_TYPES) + row.clicks_other
        )
        assert click_sum == row.total_clicks


def test_fact_daily_activity_grain_measures_and_no_final_result(
    spark: SparkSession,
    sample_oulad_dir: Path,
) -> None:
    tables = read_all_raw_tables(spark, sample_oulad_dir)
    star = build_star_schema(tables)

    fda = star["fact_daily_activity"]
    assert "final_result" not in fda.columns
    assert set(fda.columns) == {
        "code_module",
        "code_presentation",
        "id_student",
        "date",
        "activity_type_id",
        "total_clicks",
        "resource_count",
    }

    type_map = {r.activity_type: r.activity_type_id for r in star["dim_activity_type"].collect()}
    daily_rows = {
        (r.code_module, r.code_presentation, r.id_student, r.date, r.activity_type_id): r
        for r in fda.collect()
    }

    # 8 raw rows -> 6 daily rows (101 day -2 merges sites 10 & 11; 103 day 3 merges exact dup).
    assert len(daily_rows) == 6

    # Student 101 AAA day -2 oucontent: sites 10 (3) + 11 (2) -> 5 clicks, 2 distinct sites.
    r_multi = daily_rows[("AAA", "2013J", 101, -2, type_map["oucontent"])]
    assert r_multi.total_clicks == 5
    assert r_multi.resource_count == 2

    # Student 103 AAA day 3 oucontent: exact dup row (4 + 4) on site 10 -> 8 clicks, 1 site.
    r_dup = daily_rows[("AAA", "2013J", 103, 3, type_map["oucontent"])]
    assert r_dup.total_clicks == 8
    assert r_dup.resource_count == 1


def test_dim_student_raises_on_invariant_attribute_conflict(spark: SparkSession) -> None:
    conflicting_rows = [
        ("AAA", "2013J", 999, "M", "London", "HE", "10-20%", "0-35", 0, 60, "N", "Pass"),
        ("BBB", "2014B", 999, "F", "London", "HE", "10-20%", "0-35", 0, 60, "N", "Pass"),
    ]
    df = spark.createDataFrame(conflicting_rows, schema=STUDENT_INFO_SCHEMA)
    with pytest.raises(ValueError, match="conflicting dim_student"):
        build_dim_student(df)


def test_parquet_output_is_idempotent_across_repeated_runs(
    spark: SparkSession,
    sample_oulad_dir: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "processed"
    tables = read_all_raw_tables(spark, sample_oulad_dir)

    star_run_1 = build_star_schema(tables)
    write_parquet_datasets(star_run_1, out_dir)
    snap_1 = {
        name: sorted(spark.read.parquet(str(out_dir / name)).collect()) for name in star_run_1
    }

    star_run_2 = build_star_schema(tables)
    write_parquet_datasets(star_run_2, out_dir)
    snap_2 = {
        name: sorted(spark.read.parquet(str(out_dir / name)).collect()) for name in star_run_2
    }

    assert snap_1 == snap_2
