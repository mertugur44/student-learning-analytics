"""PySpark transformations building clean Parquet outputs and star-schema tables."""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from src.quality import STUDENT_INVARIANT_COLUMNS

MAJOR_ACTIVITY_TYPES: tuple[str, ...] = (
    "oucontent",
    "forumng",
    "quiz",
    "homepage",
    "subpage",
    "resource",
    "ouwiki",
    "url",
)

STUDENT_COURSE_KEYS: list[str] = ["code_module", "code_presentation", "id_student"]


def build_dim_course(courses_df: DataFrame) -> DataFrame:
    """Build dim_course with one row per (code_module, code_presentation)."""
    return (
        courses_df.select(
            "code_module",
            "code_presentation",
            "module_presentation_length",
        )
        .dropDuplicates(["code_module", "code_presentation"])
        .orderBy("code_module", "code_presentation")
    )


def build_dim_student(student_info_df: DataFrame) -> DataFrame:
    """Build dim_student with only attributes verified invariant per id_student."""
    conflict_exprs = [
        F.countDistinct(F.coalesce(F.col(col_name).cast("string"), F.lit("__NULL__"))).alias(
            f"{col_name}_n"
        )
        for col_name in STUDENT_INVARIANT_COLUMNS
    ]
    conflicts = (
        student_info_df.groupBy("id_student")
        .agg(*conflict_exprs)
        .filter(" OR ".join(f"{col_name}_n > 1" for col_name in STUDENT_INVARIANT_COLUMNS))
        .count()
    )
    if conflicts > 0:
        raise ValueError(
            f"Found {conflicts} students with conflicting dim_student invariant attributes."
        )

    return (
        student_info_df.select("id_student", *STUDENT_INVARIANT_COLUMNS)
        .dropDuplicates(["id_student"])
        .orderBy("id_student")
    )


def build_dim_activity_type(vle_df: DataFrame) -> DataFrame:
    """Build dim_activity_type with deterministic surrogate keys ordered by activity_type."""
    distinct_types = (
        vle_df.select("activity_type").filter(F.col("activity_type").isNotNull()).distinct()
    )
    order_window = Window.orderBy("activity_type")
    return distinct_types.withColumn(
        "activity_type_id", F.row_number().over(order_window).cast("int")
    ).select("activity_type_id", "activity_type")


def build_fact_daily_activity(
    student_vle_df: DataFrame,
    vle_df: DataFrame,
    dim_activity_type_df: DataFrame,
) -> DataFrame:
    """Build fact_daily_activity per (module, presentation, student, date, activity_type_id).

    Preserves exact duplicate rows in student_vle per data-quality decision and omits final_result
    so outcomes are joined from fact_student_course.
    """
    vle_lookup = vle_df.select("id_site", "code_module", "code_presentation", "activity_type")
    joined = student_vle_df.join(
        vle_lookup,
        on=["id_site", "code_module", "code_presentation"],
        how="inner",
    ).join(
        F.broadcast(dim_activity_type_df),
        on="activity_type",
        how="inner",
    )

    return joined.groupBy(
        "code_module",
        "code_presentation",
        "id_student",
        "date",
        "activity_type_id",
    ).agg(
        F.sum("sum_click").cast("int").alias("total_clicks"),
        F.countDistinct("id_site").cast("int").alias("resource_count"),
    )


def build_student_vle_features(
    student_vle_df: DataFrame,
    vle_df: DataFrame,
) -> DataFrame:
    """Compute per-(code_module, code_presentation, id_student) VLE activity features."""
    vle_lookup = vle_df.select("id_site", "code_module", "code_presentation", "activity_type")
    sv = student_vle_df.join(
        vle_lookup,
        on=["id_site", "code_module", "code_presentation"],
        how="inner",
    )

    # Longest inactivity gap: max (date - prev_date - 1) across consecutive distinct active days.
    # Consecutive days (e.g. day 1 and day 2) have a 0-day inactivity gap.
    # Students with 0 or 1 active day receive NULL.
    distinct_days = sv.select(*STUDENT_COURSE_KEYS, "date").distinct()
    day_window = Window.partitionBy(*STUDENT_COURSE_KEYS).orderBy("date")
    gaps = (
        distinct_days.withColumn("prev_date", F.lag("date").over(day_window))
        .withColumn(
            "inactivity_gap",
            F.when(
                F.col("prev_date").isNotNull(),
                F.col("date") - F.col("prev_date") - F.lit(1),
            ),
        )
        .groupBy(*STUDENT_COURSE_KEYS)
        .agg(F.max("inactivity_gap").cast("int").alias("max_inactivity_gap"))
    )

    click_exprs = [
        F.sum(F.when(F.col("activity_type") == activity_name, F.col("sum_click")).otherwise(0))
        .cast("int")
        .alias(f"clicks_{activity_name}")
        for activity_name in MAJOR_ACTIVITY_TYPES
    ]
    click_exprs.append(
        F.sum(
            F.when(
                ~F.col("activity_type").isin(*MAJOR_ACTIVITY_TYPES), F.col("sum_click")
            ).otherwise(0)
        )
        .cast("int")
        .alias("clicks_other")
    )

    agg_df = sv.groupBy(*STUDENT_COURSE_KEYS).agg(
        F.countDistinct("date").cast("int").alias("active_days"),
        F.sum("sum_click").cast("int").alias("total_clicks"),
        F.countDistinct("id_site").cast("int").alias("distinct_sites_used"),
        F.countDistinct("activity_type").cast("int").alias("distinct_activity_types_used"),
        F.min("date").cast("int").alias("first_activity_day"),
        F.max("date").cast("int").alias("last_activity_day"),
        *click_exprs,
    )

    return agg_df.join(gaps, on=STUDENT_COURSE_KEYS, how="left")


def build_student_assessment_features(
    student_assessment_df: DataFrame,
    assessments_df: DataFrame,
) -> DataFrame:
    """Compute per-(code_module, code_presentation, id_student) assessment features.

    Excludes is_banked = 1 records from first-assessment score and late-submission metrics,
    tracking their count separately in banked_assessments_count.
    """
    sa_enriched = student_assessment_df.join(
        assessments_df.select(
            "id_assessment",
            "code_module",
            "code_presentation",
            "assessment_type",
            F.col("date").alias("due_date"),
        ),
        on="id_assessment",
        how="inner",
    )

    banked_counts = (
        sa_enriched.filter(F.col("is_banked") == 1)
        .groupBy(*STUDENT_COURSE_KEYS)
        .agg(F.count("*").cast("int").alias("banked_assessments_count"))
    )

    # Exclude banked records transferred from previous presentations.
    non_banked = sa_enriched.filter(F.coalesce(F.col("is_banked"), F.lit(0)) == 0)

    # First scheduled non-Exam assessment per course presentation (earliest non-null due_date).
    first_window = Window.partitionBy("code_module", "code_presentation").orderBy(
        F.col("date").asc(), F.col("id_assessment").asc()
    )
    first_course_assessments = (
        assessments_df.filter((F.col("assessment_type") != "Exam") & F.col("date").isNotNull())
        .withColumn("rn", F.row_number().over(first_window))
        .filter(F.col("rn") == 1)
        .select(
            "code_module",
            "code_presentation",
            F.col("id_assessment").alias("first_assessment_id"),
            F.col("date").alias("first_assessment_due_date"),
        )
    )

    first_submissions = (
        non_banked.join(
            first_course_assessments,
            on=["code_module", "code_presentation"],
            how="inner",
        )
        .filter(F.col("id_assessment") == F.col("first_assessment_id"))
        .select(
            *STUDENT_COURSE_KEYS,
            F.lit(True).alias("first_assessment_submitted"),
            F.col("score").cast("double").alias("first_assessment_score"),
            F.when(
                F.col("date_submitted").isNotNull()
                & F.col("first_assessment_due_date").isNotNull(),
                F.col("date_submitted") > F.col("first_assessment_due_date"),
            ).alias("first_assessment_late"),
            F.when(
                F.col("date_submitted").isNotNull()
                & F.col("first_assessment_due_date").isNotNull(),
                (F.col("date_submitted") - F.col("first_assessment_due_date")).cast("int"),
            ).alias("first_assessment_days_late"),
        )
    )

    first_banked = (
        sa_enriched.filter(F.col("is_banked") == 1)
        .join(
            first_course_assessments,
            on=["code_module", "code_presentation"],
            how="inner",
        )
        .filter(F.col("id_assessment") == F.col("first_assessment_id"))
        .select(*STUDENT_COURSE_KEYS, F.lit(True).alias("first_assessment_banked"))
    )

    overall_non_banked = non_banked.groupBy(*STUDENT_COURSE_KEYS).agg(
        F.count("*").cast("int").alias("submitted_assessments_count"),
        F.sum(
            F.when(
                F.col("due_date").isNotNull()
                & F.col("date_submitted").isNotNull()
                & (F.col("date_submitted") > F.col("due_date")),
                1,
            ).otherwise(0)
        )
        .cast("int")
        .alias("late_submissions_count"),
    )

    return (
        overall_non_banked.join(first_submissions, on=STUDENT_COURSE_KEYS, how="full_outer")
        .join(first_banked, on=STUDENT_COURSE_KEYS, how="full_outer")
        .join(banked_counts, on=STUDENT_COURSE_KEYS, how="full_outer")
    )


def build_fact_student_course(
    student_info_df: DataFrame,
    student_registration_df: DataFrame,
    student_vle_df: DataFrame,
    vle_df: DataFrame,
    student_assessment_df: DataFrame,
    assessments_df: DataFrame,
) -> DataFrame:
    """Build one-row-per-student-course feature table matching student_info row count exactly."""
    expected_rows = student_info_df.count()

    base = student_info_df.select(
        "code_module",
        "code_presentation",
        "id_student",
        "age_band",
        "num_of_prev_attempts",
        "studied_credits",
        "final_result",
    ).join(
        student_registration_df.select(
            "code_module",
            "code_presentation",
            "id_student",
            "date_registration",
            "date_unregistration",
        ),
        on=STUDENT_COURSE_KEYS,
        how="left",
    )

    vle_features = build_student_vle_features(student_vle_df, vle_df)
    assessment_features = build_student_assessment_features(student_assessment_df, assessments_df)

    joined = base.join(vle_features, on=STUDENT_COURSE_KEYS, how="left").join(
        assessment_features, on=STUDENT_COURSE_KEYS, how="left"
    )

    zero_int_cols = [
        "active_days",
        "total_clicks",
        "distinct_sites_used",
        "distinct_activity_types_used",
        *(f"clicks_{name}" for name in MAJOR_ACTIVITY_TYPES),
        "clicks_other",
        "submitted_assessments_count",
        "late_submissions_count",
        "banked_assessments_count",
    ]

    result = joined
    for col_name in zero_int_cols:
        result = result.withColumn(col_name, F.coalesce(F.col(col_name), F.lit(0)).cast("int"))

    result = (
        result.withColumn(
            "first_assessment_submitted",
            F.coalesce(F.col("first_assessment_submitted"), F.lit(False)),
        )
        .withColumn(
            "first_assessment_banked",
            F.coalesce(F.col("first_assessment_banked"), F.lit(False)),
        )
        .withColumn("has_submitted_assessment", F.col("submitted_assessments_count") > F.lit(0))
        .withColumn("has_late_submission", F.col("late_submissions_count") > F.lit(0))
        .select(
            "code_module",
            "code_presentation",
            "id_student",
            "age_band",
            "num_of_prev_attempts",
            "studied_credits",
            "date_registration",
            "date_unregistration",
            "final_result",
            "active_days",
            "total_clicks",
            "distinct_sites_used",
            "distinct_activity_types_used",
            "first_activity_day",
            "last_activity_day",
            "max_inactivity_gap",
            *(f"clicks_{name}" for name in MAJOR_ACTIVITY_TYPES),
            "clicks_other",
            "first_assessment_submitted",
            "first_assessment_banked",
            "first_assessment_score",
            "first_assessment_late",
            "first_assessment_days_late",
            "submitted_assessments_count",
            "has_submitted_assessment",
            "late_submissions_count",
            "has_late_submission",
            "banked_assessments_count",
        )
    )

    actual_rows = result.count()
    if actual_rows != expected_rows:
        raise AssertionError(
            f"fact_student_course row count mismatch: expected {expected_rows}, got {actual_rows}"
        )

    return result


def build_star_schema(tables: dict[str, DataFrame]) -> dict[str, DataFrame]:
    """Build all dimension and fact DataFrames from raw typed tables."""
    dim_course = build_dim_course(tables["courses"])
    dim_student = build_dim_student(tables["student_info"])
    dim_activity_type = build_dim_activity_type(tables["vle"])
    fact_student_course = build_fact_student_course(
        student_info_df=tables["student_info"],
        student_registration_df=tables["student_registration"],
        student_vle_df=tables["student_vle"],
        vle_df=tables["vle"],
        student_assessment_df=tables["student_assessment"],
        assessments_df=tables["assessments"],
    )
    fact_daily_activity = build_fact_daily_activity(
        student_vle_df=tables["student_vle"],
        vle_df=tables["vle"],
        dim_activity_type_df=dim_activity_type,
    )

    return {
        "dim_course": dim_course,
        "dim_student": dim_student,
        "dim_activity_type": dim_activity_type,
        "fact_student_course": fact_student_course,
        "fact_daily_activity": fact_daily_activity,
    }


def write_parquet_datasets(datasets: dict[str, DataFrame], output_dir: Path) -> None:
    """Write DataFrames to Parquet directories using overwrite mode."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, df in datasets.items():
        target = output_dir / name
        df.write.mode("overwrite").parquet(str(target))
