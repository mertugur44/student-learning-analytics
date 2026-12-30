"""Explicit PySpark schemas and typed CSV readers for the 7 OULAD tables."""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

COURSES_SCHEMA = StructType(
    [
        StructField("code_module", StringType(), nullable=False),
        StructField("code_presentation", StringType(), nullable=False),
        StructField("module_presentation_length", IntegerType(), nullable=True),
    ]
)

ASSESSMENTS_SCHEMA = StructType(
    [
        StructField("code_module", StringType(), nullable=False),
        StructField("code_presentation", StringType(), nullable=False),
        StructField("id_assessment", IntegerType(), nullable=False),
        StructField("assessment_type", StringType(), nullable=True),
        StructField("date", IntegerType(), nullable=True),
        StructField("weight", DoubleType(), nullable=True),
    ]
)

VLE_SCHEMA = StructType(
    [
        StructField("id_site", IntegerType(), nullable=False),
        StructField("code_module", StringType(), nullable=False),
        StructField("code_presentation", StringType(), nullable=False),
        StructField("activity_type", StringType(), nullable=True),
        StructField("week_from", IntegerType(), nullable=True),
        StructField("week_to", IntegerType(), nullable=True),
    ]
)

STUDENT_INFO_SCHEMA = StructType(
    [
        StructField("code_module", StringType(), nullable=False),
        StructField("code_presentation", StringType(), nullable=False),
        StructField("id_student", IntegerType(), nullable=False),
        StructField("gender", StringType(), nullable=True),
        StructField("region", StringType(), nullable=True),
        StructField("highest_education", StringType(), nullable=True),
        StructField("imd_band", StringType(), nullable=True),
        StructField("age_band", StringType(), nullable=True),
        StructField("num_of_prev_attempts", IntegerType(), nullable=True),
        StructField("studied_credits", IntegerType(), nullable=True),
        StructField("disability", StringType(), nullable=True),
        StructField("final_result", StringType(), nullable=True),
    ]
)

STUDENT_REGISTRATION_SCHEMA = StructType(
    [
        StructField("code_module", StringType(), nullable=False),
        StructField("code_presentation", StringType(), nullable=False),
        StructField("id_student", IntegerType(), nullable=False),
        StructField("date_registration", IntegerType(), nullable=True),
        StructField("date_unregistration", IntegerType(), nullable=True),
    ]
)

STUDENT_ASSESSMENT_SCHEMA = StructType(
    [
        StructField("id_assessment", IntegerType(), nullable=False),
        StructField("id_student", IntegerType(), nullable=False),
        StructField("date_submitted", IntegerType(), nullable=True),
        StructField("is_banked", IntegerType(), nullable=True),
        StructField("score", DoubleType(), nullable=True),
    ]
)

STUDENT_VLE_SCHEMA = StructType(
    [
        StructField("code_module", StringType(), nullable=False),
        StructField("code_presentation", StringType(), nullable=False),
        StructField("id_student", IntegerType(), nullable=False),
        StructField("id_site", IntegerType(), nullable=False),
        StructField("date", IntegerType(), nullable=True),
        StructField("sum_click", IntegerType(), nullable=True),
    ]
)

TABLE_SCHEMAS: dict[str, tuple[str, StructType]] = {
    "courses": ("courses.csv", COURSES_SCHEMA),
    "assessments": ("assessments.csv", ASSESSMENTS_SCHEMA),
    "vle": ("vle.csv", VLE_SCHEMA),
    "student_info": ("studentInfo.csv", STUDENT_INFO_SCHEMA),
    "student_registration": ("studentRegistration.csv", STUDENT_REGISTRATION_SCHEMA),
    "student_assessment": ("studentAssessment.csv", STUDENT_ASSESSMENT_SCHEMA),
    "student_vle": ("studentVle.csv", STUDENT_VLE_SCHEMA),
}


def read_oulad_csv(
    spark: SparkSession,
    csv_path: Path,
    schema: StructType,
) -> DataFrame:
    """Read a single OULAD CSV with an explicit schema, converting '?' and blanks to null."""
    df = (
        spark.read.option("header", "true")
        .option("nullValue", "?")
        .option("emptyValue", None)
        .option("mode", "PERMISSIVE")
        .schema(schema)
        .csv(str(csv_path))
    )

    # Normalize trimmed string columns and ensure empty strings or '?' become null.
    exprs = []
    for field in schema.fields:
        col_name = field.name
        if isinstance(field.dataType, StringType):
            trimmed = F.trim(F.col(col_name))
            exprs.append(
                F.when((trimmed == "") | (trimmed == "?"), F.lit(None).cast(StringType()))
                .otherwise(trimmed)
                .alias(col_name)
            )
        else:
            exprs.append(F.col(col_name))
    return df.select(exprs)


def read_all_raw_tables(spark: SparkSession, raw_dir: Path) -> dict[str, DataFrame]:
    """Read all 7 OULAD CSV files using explicit schemas without inferSchema."""
    tables: dict[str, DataFrame] = {}
    for table_name, (filename, schema) in TABLE_SCHEMAS.items():
        path = raw_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Expected raw OULAD file not found: {path}")
        tables[table_name] = read_oulad_csv(spark, path, schema)
    return tables
