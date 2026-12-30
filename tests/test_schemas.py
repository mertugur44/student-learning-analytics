"""Tests for explicit schema CSV readers and '?' null handling."""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.types import DoubleType, IntegerType, StringType

from src.schemas import read_all_raw_tables


def test_read_all_raw_tables_uses_explicit_schemas_and_nulls_question_marks(
    spark: SparkSession,
    sample_oulad_dir: Path,
) -> None:
    tables = read_all_raw_tables(spark, sample_oulad_dir)

    assert set(tables.keys()) == {
        "courses",
        "assessments",
        "vle",
        "student_info",
        "student_registration",
        "student_assessment",
        "student_vle",
    }

    # Verify explicit types (not stringified or inferred differently).
    assert isinstance(tables["courses"].schema["module_presentation_length"].dataType, IntegerType)
    assert isinstance(tables["assessments"].schema["weight"].dataType, DoubleType)
    assert isinstance(tables["student_assessment"].schema["score"].dataType, DoubleType)
    assert isinstance(tables["student_info"].schema["imd_band"].dataType, StringType)

    # Verify '?' is converted to NULL across string and numeric columns.
    imd_nulls = tables["student_info"].filter("imd_band IS NULL").count()
    assert imd_nulls == 2
    assert tables["student_info"].filter("imd_band = '?'").count() == 0

    exam_date_nulls = tables["assessments"].filter("date IS NULL").count()
    assert exam_date_nulls == 2

    score_nulls = tables["student_assessment"].filter("score IS NULL").count()
    assert score_nulls == 1
