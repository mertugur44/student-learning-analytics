"""Data quality profiling and transparent issue reporting for OULAD tables."""

from __future__ import annotations

from dataclasses import dataclass

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, LongType, StringType, StructField, StructType

QUALITY_REPORT_SCHEMA = StructType(
    [
        StructField("table_name", StringType(), nullable=False),
        StructField("check_name", StringType(), nullable=False),
        StructField("category", StringType(), nullable=False),
        StructField("affected_rows", LongType(), nullable=False),
        StructField("total_rows", LongType(), nullable=False),
        StructField("affected_pct", DoubleType(), nullable=False),
        StructField("action_taken", StringType(), nullable=False),
        StructField("details", StringType(), nullable=True),
    ]
)

STUDENT_INVARIANT_COLUMNS: tuple[str, ...] = (
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "disability",
)

STUDENT_COURSE_VARYING_COLUMNS: tuple[str, ...] = (
    "age_band",
    "num_of_prev_attempts",
    "studied_credits",
)


@dataclass(frozen=True)
class QualityRecord:
    table_name: str
    check_name: str
    category: str
    affected_rows: int
    total_rows: int
    action_taken: str
    details: str | None = None

    def to_tuple(self) -> tuple[str, str, str, int, int, float, str, str | None]:
        pct = round((self.affected_rows / self.total_rows) * 100.0, 4) if self.total_rows else 0.0
        return (
            self.table_name,
            self.check_name,
            self.category,
            int(self.affected_rows),
            int(self.total_rows),
            float(pct),
            self.action_taken,
            self.details,
        )


def _count_nulls_by_column(df: DataFrame) -> dict[str, int]:
    if not df.columns:
        return {}
    row = df.select(
        [F.sum(F.col(col_name).isNull().cast("long")).alias(col_name) for col_name in df.columns]
    ).collect()[0]
    return {col_name: int(row[col_name] or 0) for col_name in df.columns}


def _count_duplicate_excess(df: DataFrame, key_cols: list[str]) -> int:
    total = df.count()
    distinct_count = df.select(key_cols).distinct().count()
    return int(total - distinct_count)


def run_data_quality_checks(
    spark: SparkSession,
    tables: dict[str, DataFrame],
) -> DataFrame:
    """Run data quality checks across all 7 OULAD tables without silently dropping rows."""
    courses = tables["courses"]
    assessments = tables["assessments"]
    vle = tables["vle"]
    student_info = tables["student_info"]
    student_registration = tables["student_registration"]
    student_assessment = tables["student_assessment"]
    student_vle = tables["student_vle"]

    row_counts = {name: df.count() for name, df in tables.items()}
    records: list[QualityRecord] = []

    # 1. Null checks across all tables (record any column with nulls)
    null_actions: dict[tuple[str, str], str] = {
        (
            "assessments",
            "date",
        ): "Kept as NULL (Exam rows); excluded from due-date/late calculations",
        ("vle", "week_from"): "Kept as NULL in processed vle table",
        ("vle", "week_to"): "Kept as NULL in processed vle table",
        ("student_info", "imd_band"): "Kept as NULL in dim_student (no imputation)",
        ("student_registration", "date_registration"): "Kept as NULL in fact_student_course",
        ("student_registration", "date_unregistration"): (
            "Kept as NULL (expected for students who did not unregister)"
        ),
        ("student_assessment", "score"): "Kept as NULL (never imputed to 0)",
    }

    for table_name, df in tables.items():
        null_map = _count_nulls_by_column(df)
        total = row_counts[table_name]
        for col_name, null_cnt in null_map.items():
            if null_cnt > 0:
                action = null_actions.get(
                    (table_name, col_name),
                    "Kept as NULL and flagged for downstream awareness",
                )
                records.append(
                    QualityRecord(
                        table_name=table_name,
                        check_name=f"null_{col_name}",
                        category="null_values",
                        affected_rows=null_cnt,
                        total_rows=total,
                        action_taken=action,
                        details=(
                            f"Column '{col_name}' contains {null_cnt:,} NULL values "
                            "(raw '?' or blank)."
                        ),
                    )
                )

    # 2. Primary-key duplicate checks on entity and bridge tables
    pk_checks: list[tuple[str, list[str]]] = [
        ("courses", ["code_module", "code_presentation"]),
        ("assessments", ["id_assessment"]),
        ("vle", ["id_site"]),
        ("student_info", ["code_module", "code_presentation", "id_student"]),
        ("student_registration", ["code_module", "code_presentation", "id_student"]),
        ("student_assessment", ["id_assessment", "id_student"]),
    ]
    for table_name, pk_cols in pk_checks:
        excess = _count_duplicate_excess(tables[table_name], pk_cols)
        records.append(
            QualityRecord(
                table_name=table_name,
                check_name="duplicate_primary_key",
                category="duplicates",
                affected_rows=excess,
                total_rows=row_counts[table_name],
                action_taken="No duplicates found; all rows kept"
                if excess == 0
                else "Flagged; kept without silent deletion",
                details=f"Key columns: {', '.join(pk_cols)}",
            )
        )

    # 3. studentVle exact duplicate rows: count, measure click impact, keep by default
    sv_totals = student_vle.agg(
        F.coalesce(F.sum("sum_click"), F.lit(0)).cast("long").alias("total_clicks"),
        F.sum(F.when(F.col("sum_click") <= 0, 1).otherwise(0)).cast("long").alias("nonpos_clicks"),
    ).collect()[0]
    total_vle_clicks = int(sv_totals["total_clicks"] or 0)
    nonpos_clicks = int(sv_totals["nonpos_clicks"] or 0)

    sv_exact_dup = (
        student_vle.groupBy(
            "code_module",
            "code_presentation",
            "id_student",
            "id_site",
            "date",
            "sum_click",
        )
        .count()
        .filter(F.col("count") > 1)
        .agg(
            F.count("*").alias("dup_groups"),
            F.coalesce(F.sum(F.col("count") - 1), F.lit(0)).cast("long").alias("excess_rows"),
            F.coalesce(F.sum((F.col("count") - 1) * F.col("sum_click")), F.lit(0))
            .cast("long")
            .alias("excess_clicks"),
            F.coalesce(F.sum("count"), F.lit(0)).cast("long").alias("involved_rows"),
        )
        .collect()[0]
    )
    excess_rows = int(sv_exact_dup["excess_rows"] or 0)
    excess_clicks = int(sv_exact_dup["excess_clicks"] or 0)
    dup_groups = int(sv_exact_dup["dup_groups"] or 0)
    involved_rows = int(sv_exact_dup["involved_rows"] or 0)
    click_impact_pct = (
        round((excess_clicks / total_vle_clicks) * 100.0, 4) if total_vle_clicks else 0.0
    )

    records.append(
        QualityRecord(
            table_name="student_vle",
            check_name="exact_duplicate_rows",
            category="duplicates",
            affected_rows=excess_rows,
            total_rows=row_counts["student_vle"],
            action_taken="Kept by default (not deduplicated)",
            details=(
                f"duplicate_groups={dup_groups:,}; involved_rows={involved_rows:,}; "
                f"excess_rows={excess_rows:,}; excess_clicks={excess_clicks:,} of "
                f"{total_vle_clicks:,} total clicks ({click_impact_pct:.2f}% impact). "
                "Cannot distinguish duplicate logging from separate same-day sessions "
                "with equal clicks."
            ),
        )
    )

    # 4. Referential integrity (orphan checks)
    orphan_si_courses = student_info.join(
        courses, ["code_module", "code_presentation"], "left_anti"
    ).count()
    orphan_sr_si = student_registration.join(
        student_info, ["code_module", "code_presentation", "id_student"], "left_anti"
    ).count()
    orphan_si_sr = student_info.join(
        student_registration, ["code_module", "code_presentation", "id_student"], "left_anti"
    ).count()
    orphan_sa_assessments = student_assessment.join(
        assessments, ["id_assessment"], "left_anti"
    ).count()
    orphan_sa_si = (
        student_assessment.join(
            assessments.select("id_assessment", "code_module", "code_presentation"),
            "id_assessment",
            "inner",
        )
        .join(student_info, ["code_module", "code_presentation", "id_student"], "left_anti")
        .count()
    )
    orphan_sv_vle = student_vle.join(
        vle, ["id_site", "code_module", "code_presentation"], "left_anti"
    ).count()
    orphan_sv_si = student_vle.join(
        student_info, ["code_module", "code_presentation", "id_student"], "left_anti"
    ).count()

    orphan_specs = [
        ("student_info", "orphan_vs_courses", orphan_si_courses),
        ("student_registration", "orphan_vs_student_info", orphan_sr_si),
        ("student_info", "orphan_vs_student_registration", orphan_si_sr),
        ("student_assessment", "orphan_vs_assessments", orphan_sa_assessments),
        ("student_assessment", "orphan_vs_student_info", orphan_sa_si),
        ("student_vle", "orphan_vs_vle", orphan_sv_vle),
        ("student_vle", "orphan_vs_student_info", orphan_sv_si),
    ]
    for table_name, check_name, cnt in orphan_specs:
        records.append(
            QualityRecord(
                table_name=table_name,
                check_name=check_name,
                category="referential_integrity",
                affected_rows=cnt,
                total_rows=row_counts[table_name],
                action_taken="No orphan rows found"
                if cnt == 0
                else "Flagged; review before FK load",
                details=None,
            )
        )

    # 5. Value range & date checks
    invalid_scores = student_assessment.filter(
        F.col("score").isNotNull() & ((F.col("score") < 0) | (F.col("score") > 100))
    ).count()
    invalid_weights = assessments.filter(
        F.col("weight").isNotNull() & ((F.col("weight") < 0) | (F.col("weight") > 100))
    ).count()
    banked_rows = student_assessment.filter(F.col("is_banked") == 1).count()

    sa_with_course = student_assessment.join(
        assessments.select("id_assessment", "code_module", "code_presentation"),
        "id_assessment",
        "inner",
    ).join(courses, ["code_module", "code_presentation"], "inner")
    sa_pre_course = sa_with_course.filter(F.col("date_submitted") < 0).count()
    sa_post_course = sa_with_course.filter(
        F.col("date_submitted") > F.col("module_presentation_length")
    ).count()

    sv_pre_course = student_vle.filter(F.col("date") < 0).count()
    sv_post_course = (
        student_vle.join(courses, ["code_module", "code_presentation"], "inner")
        .filter(F.col("date") > F.col("module_presentation_length"))
        .count()
    )

    sr_si = student_registration.join(
        student_info.select("code_module", "code_presentation", "id_student", "final_result"),
        ["code_module", "code_presentation", "id_student"],
        "inner",
    )
    unreg_before_reg = sr_si.filter(
        F.col("date_registration").isNotNull()
        & F.col("date_unregistration").isNotNull()
        & (F.col("date_unregistration") < F.col("date_registration"))
    ).count()
    withdrawn_without_unreg = sr_si.filter(
        (F.col("final_result") == "Withdrawn") & F.col("date_unregistration").isNull()
    ).count()
    non_withdrawn_with_unreg = sr_si.filter(
        (F.col("final_result") != "Withdrawn") & F.col("date_unregistration").isNotNull()
    ).count()

    records.extend(
        [
            QualityRecord(
                table_name="student_assessment",
                check_name="invalid_score_range",
                category="invalid_values",
                affected_rows=invalid_scores,
                total_rows=row_counts["student_assessment"],
                action_taken="No out-of-range scores [0, 100] found"
                if invalid_scores == 0
                else "Flagged; kept without silent deletion",
            ),
            QualityRecord(
                table_name="assessments",
                check_name="invalid_weight_range",
                category="invalid_values",
                affected_rows=invalid_weights,
                total_rows=row_counts["assessments"],
                action_taken="No out-of-range weights [0, 100] found"
                if invalid_weights == 0
                else "Flagged; kept without silent deletion",
            ),
            QualityRecord(
                table_name="student_vle",
                check_name="non_positive_sum_click",
                category="invalid_values",
                affected_rows=nonpos_clicks,
                total_rows=row_counts["student_vle"],
                action_taken="No non-positive sum_click values found"
                if nonpos_clicks == 0
                else "Flagged; kept without silent deletion",
            ),
            QualityRecord(
                table_name="student_assessment",
                check_name="banked_assessments",
                category="domain_rule",
                affected_rows=banked_rows,
                total_rows=row_counts["student_assessment"],
                action_taken=(
                    "Kept in processed student_assessment; excluded from first_assessment_score "
                    "and late-submission metrics; counted in banked_assessments_count"
                ),
                details="is_banked = 1 represents scores transferred from a previous presentation.",
            ),
            QualityRecord(
                table_name="student_vle",
                check_name="pre_course_vle_dates",
                category="date_anomaly",
                affected_rows=sv_pre_course,
                total_rows=row_counts["student_vle"],
                action_taken="Kept (valid pre-course activity when date < 0 in OULAD)",
            ),
            QualityRecord(
                table_name="student_vle",
                check_name="post_course_vle_dates",
                category="date_anomaly",
                affected_rows=sv_post_course,
                total_rows=row_counts["student_vle"],
                action_taken=(
                    "Kept (date > module_presentation_length); retained for full record fidelity"
                ),
            ),
            QualityRecord(
                table_name="student_assessment",
                check_name="pre_course_submission_dates",
                category="date_anomaly",
                affected_rows=sa_pre_course,
                total_rows=row_counts["student_assessment"],
                action_taken="Kept (date_submitted < 0; includes early/banked submissions)",
            ),
            QualityRecord(
                table_name="student_assessment",
                check_name="post_course_submission_dates",
                category="date_anomaly",
                affected_rows=sa_post_course,
                total_rows=row_counts["student_assessment"],
                action_taken=(
                    "Kept (date_submitted > module_presentation_length); flagged for transparency"
                ),
            ),
            QualityRecord(
                table_name="student_registration",
                check_name="unregistration_before_registration",
                category="date_anomaly",
                affected_rows=unreg_before_reg,
                total_rows=row_counts["student_registration"],
                action_taken="No rows with date_unregistration < date_registration"
                if unreg_before_reg == 0
                else "Flagged; kept without silent deletion",
            ),
            QualityRecord(
                table_name="student_registration",
                check_name="withdrawn_missing_unregistration_date",
                category="domain_rule",
                affected_rows=withdrawn_without_unreg,
                total_rows=row_counts["student_registration"],
                action_taken="Kept as-is; final_result='Withdrawn' has NULL date_unregistration",
            ),
            QualityRecord(
                table_name="student_registration",
                check_name="non_withdrawn_has_unregistration_date",
                category="domain_rule",
                affected_rows=non_withdrawn_with_unreg,
                total_rows=row_counts["student_registration"],
                action_taken="Kept as-is; non-Withdrawn registration carries date_unregistration",
            ),
        ]
    )

    # 6. Student attribute stability across courses (dim_student vs fact_student_course)
    distinct_students = student_info.select("id_student").distinct().count()
    for col_name in STUDENT_INVARIANT_COLUMNS + STUDENT_COURSE_VARYING_COLUMNS:
        varying_students = (
            student_info.groupBy("id_student")
            .agg(
                F.countDistinct(
                    F.coalesce(F.col(col_name).cast("string"), F.lit("__NULL__"))
                ).alias("distinct_vals")
            )
            .filter(F.col("distinct_vals") > 1)
            .count()
        )
        if col_name in STUDENT_INVARIANT_COLUMNS:
            action = (
                "Placed in dim_student (invariant across courses)"
                if varying_students == 0
                else "WARNING: Attribute varies across courses; review dim_student placement"
            )
        else:
            action = (
                "Placed in fact_student_course "
                "(varies across presentations/modules for same student)"
            )
        records.append(
            QualityRecord(
                table_name="student_info",
                check_name=f"student_attribute_variance_{col_name}",
                category="attribute_stability",
                affected_rows=varying_students,
                total_rows=distinct_students,
                action_taken=action,
                details=(
                    f"{varying_students:,} of {distinct_students:,} unique students have >1 value "
                    f"for '{col_name}' across course registrations."
                ),
            )
        )

    rows = [record.to_tuple() for record in records]
    return spark.createDataFrame(rows, schema=QUALITY_REPORT_SCHEMA)
