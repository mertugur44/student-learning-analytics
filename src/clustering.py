"""Spark ML K-Means behavioral profiling (Question 4) with within-course standardization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import psycopg2
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from src.analysis import (
    CUTOFF_DAY,
    compute_chi_square_cramers_v,
    select_earliest_student_registration,
)
from src.load import DEFAULT_SCHEMA_PATH, PostgresConfig, apply_schema

# Candidate behavioral features evaluated for collinearity before clustering.
CANDIDATE_CLUSTER_FEATURES: tuple[str, ...] = (
    "active_days_60",
    "log_total_clicks_60",
    "activity_span_60",
    "log_clicks_per_day_60",
    "distinct_activity_types_60",
    "share_oucontent_60",
    "share_forumng_60",
    "share_quiz_60",
    "share_homepage_60",
    "share_resource_60",
)

# Parsimonious 5-feature set (all pairwise within-course |r| <= 0.40 on OULAD active cohort):
# - Dropped log_total_clicks_60 (r=0.813 with active_days_60, r=0.741 with log_clicks_per_day_60)
# - Dropped activity_span_60 (r=0.617 with active_days_60, r=0.703 with log_total_clicks_60)
# - Dropped distinct_activity_types_60 (r=0.594 with active_days_60, r=0.557 with intensity)
# - Dropped share_homepage_60 (r=-0.580 with log_clicks_per_day_60) and share_resource_60
#   to avoid simplex redundancy across resource shares.
SELECTED_CLUSTER_FEATURES: tuple[str, ...] = (
    "active_days_60",
    "log_clicks_per_day_60",
    "share_oucontent_60",
    "share_forumng_60",
    "share_quiz_60",
)

K_CANDIDATES: tuple[int, ...] = (2, 3, 4, 5, 6)
MIN_CLUSTER_SHARE_PCT: float = 5.0
ZERO_ACTIVITY_CLUSTER_ID: int = -1
ZERO_ACTIVITY_LABEL: str = "No Early Activity"

APPROVED_PROFILE_LABELS: dict[int, str] = {
    0: "Active Forum Learners",
    1: "Content-Focused",
    2: "Quiz-Focused",
    3: "Low-Engagement",
    ZERO_ACTIVITY_CLUSTER_ID: ZERO_ACTIVITY_LABEL,
}


def build_clustering_features(
    fact_student_course_df: DataFrame,
    fact_daily_activity_df: DataFrame,
    dim_activity_type_df: DataFrame,
    cutoff_day: int = CUTOFF_DAY,
) -> DataFrame:
    """Build first-60-day behavioral features for the enrolled cohort.

    Outcome columns are NOT included in any feature transformation; final_result is carried
    only for post-hoc evaluation and never passed into the Spark ML pipeline.
    """
    cohort = fact_student_course_df.filter(
        (F.col("date_unregistration").isNull() & (F.col("final_result") != "Withdrawn"))
        | (F.col("date_unregistration") > F.lit(cutoff_day))
    ).select("code_module", "code_presentation", "id_student", "final_result")

    daily = (
        fact_daily_activity_df.filter(F.col("date") <= F.lit(cutoff_day))
        .join(F.broadcast(dim_activity_type_df), on="activity_type_id", how="inner")
        .join(
            cohort.select("code_module", "code_presentation", "id_student"),
            on=["code_module", "code_presentation", "id_student"],
            how="inner",
        )
    )

    # Longest inactivity gap within first 60 days (reported in summary, not used in K-Means)
    distinct_days = daily.select(
        "code_module", "code_presentation", "id_student", "date"
    ).distinct()
    day_window = Window.partitionBy("code_module", "code_presentation", "id_student").orderBy(
        "date"
    )
    gaps = (
        distinct_days.withColumn("prev_date", F.lag("date").over(day_window))
        .withColumn(
            "gap",
            F.when(
                F.col("prev_date").isNotNull(),
                F.col("date") - F.col("prev_date") - F.lit(1),
            ),
        )
        .groupBy("code_module", "code_presentation", "id_student")
        .agg(F.max("gap").cast("int").alias("max_inactivity_gap_60"))
    )

    agg = daily.groupBy("code_module", "code_presentation", "id_student").agg(
        F.countDistinct("date").cast("int").alias("active_days_60"),
        F.sum("total_clicks").cast("int").alias("total_clicks_60"),
        F.countDistinct("activity_type_id").cast("int").alias("distinct_activity_types_60"),
        (F.max("date") - F.min("date")).cast("int").alias("activity_span_60"),
        F.sum(F.when(F.col("activity_type") == "oucontent", F.col("total_clicks")).otherwise(0))
        .cast("int")
        .alias("clicks_oucontent_60"),
        F.sum(F.when(F.col("activity_type") == "forumng", F.col("total_clicks")).otherwise(0))
        .cast("int")
        .alias("clicks_forumng_60"),
        F.sum(F.when(F.col("activity_type") == "quiz", F.col("total_clicks")).otherwise(0))
        .cast("int")
        .alias("clicks_quiz_60"),
        F.sum(F.when(F.col("activity_type") == "homepage", F.col("total_clicks")).otherwise(0))
        .cast("int")
        .alias("clicks_homepage_60"),
        F.sum(F.when(F.col("activity_type") == "resource", F.col("total_clicks")).otherwise(0))
        .cast("int")
        .alias("clicks_resource_60"),
    )

    joined = (
        cohort.join(agg, on=["code_module", "code_presentation", "id_student"], how="left")
        .join(gaps, on=["code_module", "code_presentation", "id_student"], how="left")
        .fillna(
            {
                "active_days_60": 0,
                "total_clicks_60": 0,
                "distinct_activity_types_60": 0,
                "activity_span_60": 0,
                "clicks_oucontent_60": 0,
                "clicks_forumng_60": 0,
                "clicks_quiz_60": 0,
                "clicks_homepage_60": 0,
                "clicks_resource_60": 0,
            }
        )
    )

    return (
        joined.withColumn("is_active_60", F.col("active_days_60") > F.lit(0))
        .withColumn("log_total_clicks_60", F.log1p(F.col("total_clicks_60").cast("double")))
        .withColumn(
            "clicks_per_active_day_60",
            F.when(
                F.col("active_days_60") > 0,
                F.col("total_clicks_60").cast("double") / F.col("active_days_60").cast("double"),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn("log_clicks_per_day_60", F.log1p(F.col("clicks_per_active_day_60")))
        .withColumn(
            "share_oucontent_60",
            F.when(
                F.col("total_clicks_60") > 0,
                F.col("clicks_oucontent_60").cast("double")
                / F.col("total_clicks_60").cast("double"),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn(
            "share_forumng_60",
            F.when(
                F.col("total_clicks_60") > 0,
                F.col("clicks_forumng_60").cast("double") / F.col("total_clicks_60").cast("double"),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn(
            "share_quiz_60",
            F.when(
                F.col("total_clicks_60") > 0,
                F.col("clicks_quiz_60").cast("double") / F.col("total_clicks_60").cast("double"),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn(
            "share_homepage_60",
            F.when(
                F.col("total_clicks_60") > 0,
                F.col("clicks_homepage_60").cast("double")
                / F.col("total_clicks_60").cast("double"),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn(
            "share_resource_60",
            F.when(
                F.col("total_clicks_60") > 0,
                F.col("clicks_resource_60").cast("double")
                / F.col("total_clicks_60").cast("double"),
            ).otherwise(F.lit(0.0)),
        )
    )


def standardize_within_course(
    active_df: DataFrame,
    feature_cols: tuple[str, ...] = SELECTED_CLUSTER_FEATURES,
) -> tuple[DataFrame, list[str]]:
    """Standardize behavioral features within each (code_module, code_presentation).

    Uses population stddev (stddev_pop); when a feature has zero variance within a course
    (e.g., a course without quizzes), students receive z = 0.0 so they do not form a fake
    course-specific cluster.
    """
    course_window = Window.partitionBy("code_module", "code_presentation")
    out = active_df
    z_cols: list[str] = []

    for col_name in feature_cols:
        z_name = f"z_{col_name}"
        mean_col = F.avg(F.col(col_name).cast("double")).over(course_window)
        std_col = F.stddev_pop(F.col(col_name).cast("double")).over(course_window)
        out = out.withColumn(
            z_name,
            F.when(std_col > F.lit(0.0), (F.col(col_name).cast("double") - mean_col) / std_col)
            .otherwise(F.lit(0.0)),
        )
        z_cols.append(z_name)

    return out, z_cols


def select_best_k(
    k_metrics: list[dict[str, Any]],
    min_cluster_share_pct: float = MIN_CLUSTER_SHARE_PCT,
) -> dict[str, Any]:
    """Fixed pre-specified rule: highest Silhouette among k with smallest cluster >= 5%."""
    eligible = [m for m in k_metrics if m["min_cluster_pct"] >= min_cluster_share_pct]
    if not eligible:
        raise ValueError(
            f"No k satisfied minimum cluster share >= {min_cluster_share_pct:.1f}%: {k_metrics}"
        )
    return max(eligible, key=lambda m: (m["silhouette"], -m["k"]))


def validate_profile_labels(
    cluster_means: pd.DataFrame,
    labels_map: dict[int, str],
) -> None:
    """Verify semantic invariants before attaching approved profile names to cluster IDs.

    Raises ValueError if cluster ordering drifts so labels can never attach to the wrong profile:
      - 'Active Forum Learners' must have the highest mean share_forumng_60
      - 'Content-Focused' must have the highest mean share_oucontent_60
      - 'Quiz-Focused' must have the highest mean share_quiz_60
    """
    required_dominance = {
        "Active Forum Learners": "share_forumng_60",
        "Content-Focused": "share_oucontent_60",
        "Quiz-Focused": "share_quiz_60",
    }
    label_to_id = {lbl: cid for cid, lbl in labels_map.items() if cid >= 0}
    stats_by_id = cluster_means.set_index("cluster_id")

    for label, metric_col in required_dominance.items():
        if label not in label_to_id:
            continue
        assigned_id = label_to_id[label]
        if assigned_id not in stats_by_id.index:
            raise ValueError(
                f"Profile label '{label}' references missing cluster_id={assigned_id}."
            )
        top_id = int(stats_by_id[metric_col].idxmax())
        if top_id != assigned_id:
            raise ValueError(
                f"Profile label mismatch for '{label}' (cluster_id={assigned_id}): "
                f"highest mean {metric_col} belongs to cluster_id={top_id} "
                f"({stats_by_id.loc[top_id, metric_col]:.4f} vs. "
                f"{stats_by_id.loc[assigned_id, metric_col]:.4f})."
            )


def run_kmeans_profiling(
    features_df: DataFrame,
    feature_cols: tuple[str, ...] = SELECTED_CLUSTER_FEATURES,
    k_candidates: tuple[int, ...] = K_CANDIDATES,
    min_cluster_share_pct: float = MIN_CLUSTER_SHARE_PCT,
    seed: int = 42,
    profile_labels: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Run within-course standardized Spark ML K-Means on active cohort; separate zero-activity."""
    # Ensure final_result is excluded from the Spark ML input DataFrame.
    active_raw = features_df.filter(F.col("is_active_60")).cache()
    zero_raw = features_df.filter(~F.col("is_active_60"))

    # Compute candidate feature correlation matrix (within-course z-scored) for auditability.
    z_all_df, z_all_cols = standardize_within_course(
        active_raw.select("code_module", "code_presentation", *CANDIDATE_CLUSTER_FEATURES),
        feature_cols=CANDIDATE_CLUSTER_FEATURES,
    )
    corr_pd = z_all_df.select(*z_all_cols).toPandas()
    corr_pd.columns = list(CANDIDATE_CLUSTER_FEATURES)
    candidate_corr = corr_pd.corr()

    # Build clustering input STRICTLY without final_result.
    ml_input_base = active_raw.select(
        "code_module",
        "code_presentation",
        "id_student",
        *feature_cols,
    )
    assert "final_result" not in ml_input_base.columns

    z_df, z_cols = standardize_within_course(ml_input_base, feature_cols=feature_cols)
    z_df = z_df.cache()

    assembler = VectorAssembler(inputCols=z_cols, outputCol="raw_features")
    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withMean=True,
        withStd=True,
    )
    evaluator = ClusteringEvaluator(
        featuresCol="features",
        predictionCol="raw_cluster",
        metricName="silhouette",
        distanceMeasure="squaredEuclidean",
    )

    active_count = z_df.count()
    k_metrics: list[dict[str, Any]] = []
    predictions_by_k: dict[int, DataFrame] = {}

    for k in k_candidates:
        kmeans = KMeans(
            k=k,
            seed=seed,
            featuresCol="features",
            predictionCol="raw_cluster",
            initMode="k-means||",
            maxIter=50,
        )
        model = Pipeline(stages=[assembler, scaler, kmeans]).fit(z_df)
        pred = model.transform(z_df).select(
            "code_module", "code_presentation", "id_student", "raw_cluster"
        )
        pred_full = model.transform(z_df)
        silhouette = float(evaluator.evaluate(pred_full))
        counts = (
            pred.groupBy("raw_cluster").count().toPandas().sort_values("count", ascending=True)
        )
        min_count = int(counts["count"].iloc[0])
        min_pct = 100.0 * min_count / active_count if active_count else 0.0
        k_metrics.append(
            {
                "k": k,
                "silhouette": round(silhouette, 4),
                "min_cluster_count": min_count,
                "min_cluster_pct": round(min_pct, 2),
                "eligible": min_pct >= min_cluster_share_pct,
            }
        )
        predictions_by_k[k] = pred

    chosen = select_best_k(k_metrics, min_cluster_share_pct=min_cluster_share_pct)
    best_k = int(chosen["k"])
    best_pred = predictions_by_k[best_k]

    # Deterministic cluster re-indexing by descending mean active_days_60 (0 = highest activity).
    active_with_raw = active_raw.join(
        best_pred, on=["code_module", "code_presentation", "id_student"], how="inner"
    )
    cluster_order = (
        active_with_raw.groupBy("raw_cluster")
        .agg(
            F.avg("active_days_60").alias("mean_days"),
            F.avg("total_clicks_60").alias("mean_clicks"),
        )
        .orderBy(F.col("mean_days").desc(), F.col("mean_clicks").desc())
        .collect()
    )
    remap = {int(row["raw_cluster"]): new_id for new_id, row in enumerate(cluster_order)}

    mapping_expr = F.lit(None).cast("int")
    for raw_id, new_id in remap.items():
        mapping_expr = F.when(F.col("raw_cluster") == F.lit(raw_id), F.lit(new_id)).otherwise(
            mapping_expr
        )

    if profile_labels is not None:
        labels_map = {i: profile_labels.get(i, f"Cluster {i}") for i in range(best_k)}
    elif best_k == 4:
        labels_map = {i: APPROVED_PROFILE_LABELS[i] for i in range(best_k)}
    else:
        labels_map = {i: f"Cluster {i}" for i in range(best_k)}

    active_reindexed = active_with_raw.withColumn("cluster_id", mapping_expr).drop("raw_cluster")
    cluster_means_pd = (
        active_reindexed.groupBy("cluster_id")
        .agg(
            F.avg("share_oucontent_60").alias("share_oucontent_60"),
            F.avg("share_forumng_60").alias("share_forumng_60"),
            F.avg("share_quiz_60").alias("share_quiz_60"),
        )
        .toPandas()
    )
    validate_profile_labels(cluster_means_pd, labels_map)

    label_expr = F.lit(None).cast("string")
    for cid, lbl in labels_map.items():
        label_expr = F.when(F.col("cluster_id") == F.lit(cid), F.lit(lbl)).otherwise(label_expr)

    active_assigned = active_reindexed.withColumn("profile_label", label_expr)

    zero_label = (profile_labels or APPROVED_PROFILE_LABELS).get(
        ZERO_ACTIVITY_CLUSTER_ID, ZERO_ACTIVITY_LABEL
    )
    zero_assigned = zero_raw.withColumn(
        "cluster_id", F.lit(ZERO_ACTIVITY_CLUSTER_ID).cast("int")
    ).withColumn("profile_label", F.lit(zero_label))

    all_assigned = active_assigned.unionByName(zero_assigned)

    profile_table_cols = [
        "code_module",
        "code_presentation",
        "id_student",
        "cluster_id",
        "profile_label",
        "is_active_60",
        "active_days_60",
        "total_clicks_60",
        "clicks_per_active_day_60",
        "distinct_activity_types_60",
        "share_oucontent_60",
        "share_forumng_60",
        "share_quiz_60",
    ]
    student_profiles_df = all_assigned.select(*profile_table_cols)

    # Collect for rich summaries, course distribution audit, and outcome chi-square tests.
    eval_pd = all_assigned.select(
        *profile_table_cols,
        "final_result",
        "max_inactivity_gap_60",
        "activity_span_60",
    ).toPandas()
    eval_pd["is_passed"] = eval_pd["final_result"].isin(["Pass", "Distinction"]).astype(int)
    eval_pd["course_presentation"] = eval_pd["code_module"] + "_" + eval_pd["code_presentation"]

    active_pd = eval_pd[eval_pd["is_active_60"]].copy()
    z_df.unpersist()
    active_raw.unpersist()

    # Profile summary table (active clusters 0..k-1 + separate zero-activity group -1)
    summary_rows = []
    total_cohort = len(eval_pd)
    total_active = len(active_pd)
    for cid in [*range(best_k), ZERO_ACTIVITY_CLUSTER_ID]:
        sub = eval_pd[eval_pd["cluster_id"] == cid]
        n = len(sub)
        if n == 0:
            continue
        summary_rows.append(
            {
                "cluster_id": cid,
                "profile_label": str(sub["profile_label"].iloc[0]),
                "is_active_60": bool(sub["is_active_60"].iloc[0]),
                "n_registrations": n,
                "pct_of_cohort": round(100.0 * n / total_cohort, 2),
                "pct_of_active": round(100.0 * n / total_active, 2) if cid >= 0 else 0.0,
                "unique_students": int(sub["id_student"].nunique()),
                "pass_rate_pct": round(100.0 * float(sub["is_passed"].mean()), 2),
                "distinction_pct": round(
                    100.0 * float((sub["final_result"] == "Distinction").mean()), 2
                ),
                "pass_only_pct": round(100.0 * float((sub["final_result"] == "Pass").mean()), 2),
                "fail_pct": round(100.0 * float((sub["final_result"] == "Fail").mean()), 2),
                "withdrawn_pct": round(
                    100.0 * float((sub["final_result"] == "Withdrawn").mean()), 2
                ),
                "mean_active_days_60": round(float(sub["active_days_60"].mean()), 2),
                "median_active_days_60": round(float(sub["active_days_60"].median()), 2),
                "mean_total_clicks_60": round(float(sub["total_clicks_60"].mean()), 1),
                "median_total_clicks_60": round(float(sub["total_clicks_60"].median()), 1),
                "mean_clicks_per_day_60": round(float(sub["clicks_per_active_day_60"].mean()), 2),
                "median_clicks_per_day_60": round(
                    float(sub["clicks_per_active_day_60"].median()), 2
                ),
                "mean_distinct_types_60": round(float(sub["distinct_activity_types_60"].mean()), 2),
                "median_max_gap_60": round(float(sub["max_inactivity_gap_60"].dropna().median()), 1)
                if sub["max_inactivity_gap_60"].notna().any()
                else float("nan"),
                "mean_share_oucontent_pct": round(
                    100.0 * float(sub["share_oucontent_60"].mean()), 1
                ),
                "mean_share_forumng_pct": round(100.0 * float(sub["share_forumng_60"].mean()), 1),
                "mean_share_quiz_pct": round(100.0 * float(sub["share_quiz_60"].mean()), 1),
            }
        )
    profile_summary = pd.DataFrame(summary_rows)

    # Course distribution audit across active clusters (Requirement #1)
    module_ct_counts = pd.crosstab(active_pd["cluster_id"], active_pd["code_module"])
    module_ct_pct = (module_ct_counts.div(module_ct_counts.sum(axis=1), axis=0) * 100.0).round(2)
    baseline_module_pct = (
        active_pd["code_module"].value_counts(normalize=True).sort_index() * 100.0
    ).round(2)
    pres_ct_counts = pd.crosstab(active_pd["cluster_id"], active_pd["course_presentation"])
    pres_ct_pct = (pres_ct_counts.div(pres_ct_counts.sum(axis=1), axis=0) * 100.0).round(2)

    course_concentration_rows = []
    for cid in range(best_k):
        top_mod = str(module_ct_pct.loc[cid].idxmax())
        top_mod_pct = float(module_ct_pct.loc[cid].max())
        top_pres = str(pres_ct_pct.loc[cid].idxmax())
        top_pres_pct = float(pres_ct_pct.loc[cid].max())
        course_concentration_rows.append(
            {
                "cluster_id": cid,
                "n_modules_present": int((module_ct_counts.loc[cid] > 0).sum()),
                "n_presentations_present": int((pres_ct_counts.loc[cid] > 0).sum()),
                "top_module": top_mod,
                "top_module_pct": top_mod_pct,
                "top_module_baseline_pct": float(baseline_module_pct[top_mod]),
                "top_presentation": top_pres,
                "top_presentation_pct": top_pres_pct,
            }
        )
    course_concentration = pd.DataFrame(course_concentration_rows)
    cluster_module_assoc = compute_chi_square_cramers_v(active_pd, "cluster_id", "code_module")
    cluster_pres_assoc = compute_chi_square_cramers_v(
        active_pd, "cluster_id", "course_presentation"
    )

    # Outcome chi-square tests (active clusters, full cohort w/ No Activity, single-student check)
    outcome_binary_active = compute_chi_square_cramers_v(active_pd, "cluster_id", "is_passed")
    outcome_4class_active = compute_chi_square_cramers_v(active_pd, "cluster_id", "final_result")
    outcome_binary_full = compute_chi_square_cramers_v(eval_pd, "cluster_id", "is_passed")

    single_active_pd = select_earliest_student_registration(active_pd)
    outcome_binary_single = compute_chi_square_cramers_v(
        single_active_pd, "cluster_id", "is_passed"
    )

    return {
        "selected_features": list(feature_cols),
        "candidate_corr": candidate_corr,
        "k_metrics": pd.DataFrame(k_metrics),
        "best_k": best_k,
        "best_silhouette": float(chosen["silhouette"]),
        "student_profiles_df": student_profiles_df,
        "eval_pd": eval_pd,
        "profile_summary": profile_summary,
        "module_distribution_pct": module_ct_pct,
        "baseline_module_pct": baseline_module_pct,
        "course_concentration": course_concentration,
        "cluster_module_assoc": cluster_module_assoc,
        "cluster_pres_assoc": cluster_pres_assoc,
        "outcome_binary_active": outcome_binary_active,
        "outcome_4class_active": outcome_4class_active,
        "outcome_binary_full": outcome_binary_full,
        "outcome_binary_single": outcome_binary_single,
    }


def save_student_profiles(
    student_profiles_df: DataFrame,
    config: PostgresConfig,
    parquet_path: Path = Path("data/processed/star/student_profiles"),
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> int:
    """Persist student_profiles idempotently to Parquet and PostgreSQL, returning row count."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    student_profiles_df.write.mode("overwrite").parquet(str(parquet_path))

    # Reload from Parquet so Spark writes to PostgreSQL in a single deterministic pass.
    spark = SparkSession.getActiveSession()
    assert spark is not None
    to_load = spark.read.parquet(str(parquet_path))

    apply_schema(config, schema_path=schema_path)
    with (
        psycopg2.connect(
            host=config.host,
            port=config.port,
            dbname=config.database,
            user=config.user,
            password=config.password,
        ) as conn,
        conn.cursor() as cur,
    ):
        cur.execute("TRUNCATE TABLE student_profiles;")

    (
        to_load.repartition(4)
        .write.mode("append")
        .option("numPartitions", "4")
        .jdbc(
            url=config.jdbc_url,
            table="student_profiles",
            properties=config.jdbc_properties,
        )
    )

    with (
        psycopg2.connect(
            host=config.host,
            port=config.port,
            dbname=config.database,
            user=config.user,
            password=config.password,
        ) as conn,
        conn.cursor() as cur,
    ):
        cur.execute("ANALYZE student_profiles;")
        cur.execute("SELECT COUNT(*) FROM student_profiles;")
        return int(cur.fetchone()[0])
