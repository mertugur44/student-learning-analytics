"""Unit tests for Phase 2 Spark ML K-Means clustering (Question 4)."""

from __future__ import annotations

import pandas as pd
import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.clustering import (
    APPROVED_PROFILE_LABELS,
    SELECTED_CLUSTER_FEATURES,
    ZERO_ACTIVITY_CLUSTER_ID,
    build_clustering_features,
    run_kmeans_profiling,
    select_best_k,
    standardize_within_course,
    validate_profile_labels,
)


def _make_synthetic_star_tables(spark: SparkSession):
    """Build synthetic star tables with 2 courses, 2 active profiles, and 0-activity students."""
    fsc_rows = []
    fda_rows = []

    # Course AAA (low scale) & Course BBB (3x higher click scale) to test within-course z-scoring.
    # For each course:
    # - 15 high-engagement forum-heavy students (Pass)
    # - 15 low-engagement content-only students (Fail)
    # - 2 zero-activity students (Withdrawn after day 60 -> still in cohort, excluded from K-Means)
    # - 2 early withdrawals (date_unregistration = 20 -> excluded from cohort)
    for mod, scale in (("AAA", 1), ("BBB", 3)):
        sid = 1000 if mod == "AAA" else 2000
        # Group A: frequent, intensive, forum + quiz heavy
        for _ in range(15):
            sid += 1
            fsc_rows.append((mod, "2013J", sid, None, "Pass"))
            for day in range(1, 25):
                fda_rows.append((mod, "2013J", sid, day, 2, 10 * scale, 2))  # forumng
                fda_rows.append((mod, "2013J", sid, day, 3, 8 * scale, 1))   # quiz
                fda_rows.append((mod, "2013J", sid, day, 1, 2 * scale, 1))   # oucontent
        # Group B: infrequent, light, content-only
        for _ in range(15):
            sid += 1
            fsc_rows.append((mod, "2013J", sid, None, "Fail"))
            for day in (5, 25, 45):
                fda_rows.append((mod, "2013J", sid, day, 1, 4 * scale, 1))   # oucontent
        # Zero activity within first 60 days (active only on day 75 -> 0 in <=60)
        for _ in range(2):
            sid += 1
            fsc_rows.append((mod, "2013J", sid, 90, "Withdrawn"))
            fda_rows.append((mod, "2013J", sid, 75, 1, 5, 1))
        # Early withdrawal (excluded from 60-day cohort)
        for _ in range(2):
            sid += 1
            fsc_rows.append((mod, "2013J", sid, 20, "Withdrawn"))
            fda_rows.append((mod, "2013J", sid, 5, 1, 5, 1))

    fsc = spark.createDataFrame(
        fsc_rows,
        ["code_module", "code_presentation", "id_student", "date_unregistration", "final_result"],
    )
    fda = spark.createDataFrame(
        fda_rows,
        [
            "code_module",
            "code_presentation",
            "id_student",
            "date",
            "activity_type_id",
            "total_clicks",
            "resource_count",
        ],
    )
    dat = spark.createDataFrame(
        [(1, "oucontent"), (2, "forumng"), (3, "quiz"), (4, "homepage"), (5, "resource")],
        ["activity_type_id", "activity_type"],
    )
    return fsc, fda, dat


def test_select_best_k_enforces_min_cluster_share_rule() -> None:
    metrics = [
        {"k": 2, "silhouette": 0.41, "min_cluster_pct": 40.0},
        {"k": 3, "silhouette": 0.55, "min_cluster_pct": 3.2},  # ineligible (<5%)
        {"k": 4, "silhouette": 0.46, "min_cluster_pct": 12.5},
    ]
    chosen = select_best_k(metrics, min_cluster_share_pct=5.0)
    assert chosen["k"] == 4


def test_validate_profile_labels_passes_when_matching_and_raises_on_mismatch() -> None:
    valid_means = pd.DataFrame(
        [
            (0, 0.37, 0.15, 0.08),
            (1, 0.11, 0.38, 0.08),
            (2, 0.11, 0.17, 0.39),
            (3, 0.18, 0.15, 0.08),
        ],
        columns=["cluster_id", "share_forumng_60", "share_oucontent_60", "share_quiz_60"],
    )
    validate_profile_labels(valid_means, APPROVED_PROFILE_LABELS)

    # Swapping cluster 1 (Content-Focused) and cluster 2 (Quiz-Focused) must raise ValueError.
    swapped = {
        **APPROVED_PROFILE_LABELS,
        1: "Quiz-Focused",
        2: "Content-Focused",
    }
    with pytest.raises(ValueError, match="Profile label mismatch"):
        validate_profile_labels(valid_means, swapped)

    # Assigning Active Forum Learners to a cluster without highest forum share must raise.
    wrong_forum = {
        **APPROVED_PROFILE_LABELS,
        0: "Low-Engagement",
        3: "Active Forum Learners",
    }
    with pytest.raises(ValueError, match="Active Forum Learners"):
        validate_profile_labels(valid_means, wrong_forum)


def test_standardize_within_course_zero_mean_and_zero_variance_safe(spark: SparkSession) -> None:
    df = spark.createDataFrame(
        [
            ("AAA", "2013J", 1, 10.0, 0.0),
            ("AAA", "2013J", 2, 20.0, 0.0),
            ("BBB", "2013J", 3, 100.0, 0.2),
            ("BBB", "2013J", 4, 200.0, 0.8),
        ],
        ["code_module", "code_presentation", "id_student", "active_days_60", "share_quiz_60"],
    )
    z_df, z_cols = standardize_within_course(df, feature_cols=("active_days_60", "share_quiz_60"))
    assert z_cols == ["z_active_days_60", "z_share_quiz_60"]
    rows = {r["id_student"]: r for r in z_df.collect()}
    # Course AAA has constant share_quiz_60=0.0 -> z must be 0.0 (no NaN)
    assert rows[1]["z_share_quiz_60"] == pytest.approx(0.0, abs=1e-9)
    assert rows[2]["z_share_quiz_60"] == pytest.approx(0.0, abs=1e-9)
    # Course AAA and BBB active_days_60 standardized identically (-1, +1) despite 10x scale diff
    assert rows[1]["z_active_days_60"] == pytest.approx(-1.0, abs=1e-9)
    assert rows[3]["z_active_days_60"] == pytest.approx(-1.0, abs=1e-9)
    assert rows[2]["z_active_days_60"] == pytest.approx(1.0, abs=1e-9)
    assert rows[4]["z_active_days_60"] == pytest.approx(1.0, abs=1e-9)


def test_kmeans_separates_zero_activity_and_ignores_final_result(spark: SparkSession) -> None:
    fsc, fda, dat = _make_synthetic_star_tables(spark)
    features = build_clustering_features(fsc, fda, dat, cutoff_day=60)

    # Cohort has 64 rows (60 active + 4 zero-activity); 4 early withdrawals excluded
    assert features.count() == 64
    assert features.filter(~F.col("is_active_60")).count() == 4

    res_orig = run_kmeans_profiling(
        features,
        feature_cols=SELECTED_CLUSTER_FEATURES,
        k_candidates=(2, 3),
        min_cluster_share_pct=5.0,
        seed=42,
    )

    # Zero-activity students must receive cluster_id = -1 and never enter K-Means clusters
    profiles_pd = res_orig["student_profiles_df"].toPandas()
    assert len(profiles_pd) == 64
    zero_rows = profiles_pd[~profiles_pd["is_active_60"]]
    assert len(zero_rows) == 4
    assert set(zero_rows["cluster_id"]) == {ZERO_ACTIVITY_CLUSTER_ID}

    # Within-course z-scoring prevents AAA vs BBB separation -> best k=2, balanced across AAA/BBB
    assert res_orig["best_k"] == 2
    assert res_orig["best_silhouette"] > 0.8
    mod_pct = res_orig["module_distribution_pct"]
    assert mod_pct.loc[0, "AAA"] == pytest.approx(50.0, abs=1e-6)
    assert mod_pct.loc[0, "BBB"] == pytest.approx(50.0, abs=1e-6)

    # Target leakage test: flipping final_result MUST produce identical cluster assignments!
    flipped = features.withColumn(
        "final_result",
        F.when(F.col("final_result") == "Pass", F.lit("Fail")).otherwise(F.lit("Pass")),
    )
    res_flipped = run_kmeans_profiling(
        flipped,
        feature_cols=SELECTED_CLUSTER_FEATURES,
        k_candidates=(2, 3),
        min_cluster_share_pct=5.0,
        seed=42,
    )
    a = (
        res_orig["student_profiles_df"]
        .select("id_student", "cluster_id")
        .orderBy("id_student")
        .collect()
    )
    b = (
        res_flipped["student_profiles_df"]
        .select("id_student", "cluster_id")
        .orderBy("id_student")
        .collect()
    )
    assert a == b
