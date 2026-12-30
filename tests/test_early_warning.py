"""Unit tests for the Phase 3 day-28 early-warning features, leakage guard, and metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.early_warning import (
    NO_ACTIVITY_DAYS_SINCE,
    assign_risk_level,
    attach_labels,
    best_f1_threshold,
    build_cohort_28,
    build_features_28,
    build_pipeline,
    evaluate_predictions,
    roc_auc,
    select_model,
    select_uncorrelated_features,
    top_share_mask,
)
from src.powerbi_prep import sql_select_body

INFO_COLS = [
    "code_module",
    "code_presentation",
    "id_student",
    "num_of_prev_attempts",
    "studied_credits",
    "final_result",
]
REG_COLS = ["code_module", "code_presentation", "id_student", "date_registration",
            "date_unregistration"]
ASSESS_COLS = ["code_module", "code_presentation", "id_assessment", "assessment_type", "date"]
SA_COLS = ["id_assessment", "id_student", "date_submitted", "is_banked", "score"]
FDA_COLS = ["code_module", "code_presentation", "id_student", "date", "activity_type_id",
            "total_clicks"]


def _base_rows() -> dict[str, list[tuple]]:
    """Hand-calculated scenario (AAA 2013J, TMA 1 due day 19, TMA 2 due day 50).

    1: active days -2, 5, 20 (clicks 10, 20, 30), TMA1 on day 18 score 80 -> included
    2: no VLE <= 28, no submission -> missed due assessment -> included
    3: unregistered day 20 -> excluded
    4: Withdrawn with NULL unregistration -> excluded
    5: registered day 40 -> excluded
    6: TMA1 banked (day -1), quiz clicks on day 28 only -> included
    """
    info = [
        ("AAA", "2013J", 1, 0, 60, "Pass"),
        ("AAA", "2013J", 2, 1, 120, "Fail"),
        ("AAA", "2013J", 3, 0, 60, "Withdrawn"),
        ("AAA", "2013J", 4, 0, 60, "Withdrawn"),
        ("AAA", "2013J", 5, 0, 60, "Pass"),
        ("AAA", "2013J", 6, 2, 30, "Pass"),
    ]
    reg = [
        ("AAA", "2013J", 1, -10, None),
        ("AAA", "2013J", 2, -5, 100),
        ("AAA", "2013J", 3, -5, 20),
        ("AAA", "2013J", 4, -5, None),
        ("AAA", "2013J", 5, 40, None),
        ("AAA", "2013J", 6, None, None),
    ]
    assessments = [
        ("AAA", "2013J", 101, "TMA", 19),
        ("AAA", "2013J", 102, "TMA", 50),
        ("AAA", "2013J", 103, "Exam", None),
    ]
    sa = [
        (101, 1, 18, 0, 80.0),
        (102, 1, 49, 0, 10.0),  # after day 28 -> must be ignored
        (101, 6, -1, 1, 70.0),  # banked
        (101, 2, 35, 0, 90.0),  # late, after day 28 -> student 2 still missed it
    ]
    fda = [
        ("AAA", "2013J", 1, -2, 1, 10),  # oucontent
        ("AAA", "2013J", 1, 5, 2, 20),   # forumng
        ("AAA", "2013J", 1, 20, 1, 30),  # oucontent
        ("AAA", "2013J", 1, 40, 2, 99),  # after day 28 -> ignored
        ("AAA", "2013J", 2, 45, 1, 50),  # after day 28 -> ignored
        ("AAA", "2013J", 6, 28, 3, 8),   # quiz on day 28
        ("AAA", "2013J", 3, 5, 1, 7),    # excluded student
    ]
    return {"info": info, "reg": reg, "assessments": assessments, "sa": sa, "fda": fda}


def _frames(spark: SparkSession, rows: dict[str, list[tuple]]) -> dict[str, DataFrame]:
    return {
        "info": spark.createDataFrame(
            rows["info"],
            "code_module string, code_presentation string, id_student int, "
            "num_of_prev_attempts int, studied_credits int, final_result string",
        ),
        "reg": spark.createDataFrame(
            rows["reg"],
            "code_module string, code_presentation string, id_student int, "
            "date_registration int, date_unregistration int",
        ),
        "assessments": spark.createDataFrame(
            rows["assessments"],
            "code_module string, code_presentation string, id_assessment int, "
            "assessment_type string, date int",
        ),
        "sa": spark.createDataFrame(
            rows["sa"],
            "id_assessment int, id_student int, date_submitted int, is_banked int, score double",
        ),
        "fda": spark.createDataFrame(
            rows["fda"],
            "code_module string, code_presentation string, id_student int, date int, "
            "activity_type_id int, total_clicks int",
        ),
        "dat": spark.createDataFrame(
            [(1, "oucontent"), (2, "forumng"), (3, "quiz")],
            "activity_type_id int, activity_type string",
        ),
    }


def _features(spark: SparkSession, rows: dict[str, list[tuple]]) -> pd.DataFrame:
    f = _frames(spark, rows)
    cohort = build_cohort_28(f["info"], f["reg"])
    feats = build_features_28(cohort, f["assessments"], f["sa"], f["fda"], f["dat"])
    return feats.toPandas().sort_values("id_student").reset_index(drop=True)


def test_cohort_28_exclusions(spark: SparkSession) -> None:
    f = _frames(spark, _base_rows())
    status = {
        r["id_student"]: r["cohort_status"]
        for r in build_cohort_28(f["info"], f["reg"]).collect()
    }
    assert status == {
        1: "included_enrolled_at_28",
        2: "included_enrolled_at_28",
        3: "excluded_unregistered_le_28",
        4: "excluded_withdrawn_null_unreg",
        5: "excluded_registered_after_28",
        6: "included_enrolled_at_28",
    }


def test_day28_features_hand_calculated(spark: SparkSession) -> None:
    df = _features(spark, _base_rows())
    assert list(df["id_student"]) == [1, 2, 6]
    assert "final_result" not in df.columns
    s1, s2, s6 = (df.iloc[i] for i in range(3))

    assert s1["active_days_28"] == 3
    assert s1["total_clicks_28"] == 60
    assert s1["days_since_last_activity_28"] == 8
    assert s1["log_clicks_per_active_day_28"] == pytest.approx(np.log1p(20.0))
    assert s1["share_oucontent_28"] == pytest.approx(40 / 60)
    assert s1["share_forumng_28"] == pytest.approx(20 / 60)
    assert s1["submitted_assessments_28"] == 1
    assert s1["mean_score_28"] == pytest.approx(80.0)
    assert s1["missed_due_assessment_28"] == 0
    assert s1["is_february_presentation"] == 0

    assert s2["active_days_28"] == 0
    assert s2["days_since_last_activity_28"] == NO_ACTIVITY_DAYS_SINCE
    assert s2["submitted_assessments_28"] == 0
    assert pd.isna(s2["mean_score_28"])
    assert s2["missed_due_assessment_28"] == 1

    assert s6["has_banked_assessment_28"] == 1
    assert s6["missed_due_assessment_28"] == 0  # banked counts as delivered
    assert s6["submitted_assessments_28"] == 0
    assert s6["days_since_last_activity_28"] == 0
    assert s6["share_quiz_28"] == pytest.approx(1.0)
    assert pd.isna(s6["date_registration"])


def test_features_unchanged_when_post_day28_data_changes(spark: SparkSession) -> None:
    """Leakage guard: data after day 28 and outcomes must not change the feature matrix."""
    base = _base_rows()
    original = _features(spark, base)

    mutated = {k: list(v) for k, v in base.items()}
    # Outcomes flipped (Withdrawn rows kept as-is because they define the day-28 cohort rule).
    flip = {"Pass": "Fail", "Fail": "Distinction"}
    mutated["info"] = [(*r[:5], flip.get(r[5], r[5])) for r in base["info"]]
    # Later unregistration date that is still after day 28.
    mutated["reg"] = [
        (*r[:4], 29) if r[2] == 2 else r for r in base["reg"]
    ]
    # Extra VLE activity and submissions after day 28; post-28 score changed.
    mutated["fda"] += [
        ("AAA", "2013J", 1, 29, 3, 500),
        ("AAA", "2013J", 2, 60, 2, 300),
        ("AAA", "2013J", 6, 200, 1, 1),
    ]
    mutated["sa"] = [
        (102, 1, 49, 0, 99.0) if r[:2] == (102, 1) else r for r in base["sa"]
    ] + [(102, 2, 51, 0, 100.0), (102, 6, 30, 0, 5.0)]

    changed = _features(spark, mutated)
    pd.testing.assert_frame_equal(original, changed)


def test_attach_labels_split_and_target(spark: SparkSession) -> None:
    rows = _base_rows()
    rows["info"].append(("BBB", "2014B", 7, 0, 60, "Withdrawn"))
    rows["reg"].append(("BBB", "2014B", 7, -3, 90))
    f = _frames(spark, rows)
    cohort = build_cohort_28(f["info"], f["reg"])
    feats = build_features_28(cohort, f["assessments"], f["sa"], f["fda"], f["dat"])
    out = {r["id_student"]: r for r in attach_labels(feats, f["info"]).collect()}
    assert out[1]["label"] == 0 and out[1]["split"] == "train"
    assert out[2]["label"] == 1
    assert out[7]["label"] == 1 and out[7]["split"] == "test"
    assert all(0 <= r["fold"] < 5 for r in out.values())


def test_pipeline_imputes_missing_values_and_scores(spark: SparkSession) -> None:
    rows = [(float(i % 7), None if i % 5 == 0 else 50.0 + i, i % 2) for i in range(40)]
    df = spark.createDataFrame(rows, "active_days_28 double, mean_score_28 double, label int")
    for name in ("logistic_regression", "gbt"):
        model = build_pipeline(name, ["active_days_28", "mean_score_28"]).fit(df)
        assert model.transform(df).filter(F.col("probability").isNull()).count() == 0


def test_metric_helpers_match_hand_calculation() -> None:
    y = np.array([1, 1, 0, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.05])
    # positive-negative pairs ranked correctly: (0.9,0.8 beat all 3 neg) + (0.1 beats 0.05) = 7/9
    assert roc_auc(y, s) == pytest.approx(7 / 9)
    assert roc_auc(np.array([1, 0]), np.array([0.5, 0.5])) == pytest.approx(0.5)

    thr, f1 = best_f1_threshold(y, s)
    assert thr == pytest.approx(0.8)
    assert f1 == pytest.approx(0.8)

    mask = top_share_mask(np.array([0.1, 0.9, 0.5, 0.5, 0.2]), share=0.4)
    assert mask.tolist() == [False, True, True, False, False]

    m = evaluate_predictions(y, s, threshold=0.75)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 0, 1, 3)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["top20_n"] == 2 and m["top20_true_at_risk"] == 2

    everyone = evaluate_predictions(y, np.zeros(6), threshold=None)
    assert everyone["recall"] == pytest.approx(1.0)
    assert everyone["precision"] == pytest.approx(0.5)
    # Constant score must equal base rate for both PR-AUC and top-20% precision (tie-unbiased).
    assert everyone["pr_auc"] == pytest.approx(0.5)
    assert everyone["top20_precision"] == pytest.approx(0.5)
    assert everyone["top20_recall"] == pytest.approx(2 / 6)

    # Boundary ties: 1 row strictly above (y=1), 4 rows tied at 0.5 (1 positive of 4 -> 0.25).
    # Top 40% of 5 = 2 rows -> 1 + 1 * 0.25 = 1.25 expected positives -> precision 0.625.
    m_tie = evaluate_predictions(
        np.array([1, 1, 0, 0, 0]),
        np.array([0.9, 0.5, 0.5, 0.5, 0.5]),
        threshold=0.7,
        top_share=0.4,
    )
    assert m_tie["top20_precision"] == pytest.approx(1.25 / 2)


def test_model_selection_rule_requires_001_auc_gain() -> None:
    assert select_model(0.800, 0.809) == "logistic_regression"
    assert select_model(0.800, 0.810) == "gbt"
    assert select_model(0.800, 0.790) == "logistic_regression"


def test_risk_levels_and_correlation_filter() -> None:
    levels = assign_risk_level(np.array([0.1, 0.5, 0.79, 0.8]), medium_cut=0.5, high_cut=0.8)
    assert levels.tolist() == ["Low", "Medium", "Medium", "High"]

    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    df = pd.DataFrame({"a": a, "b": a * 2 + rng.normal(scale=0.01, size=200),
                       "c": rng.normal(size=200)})
    kept, dropped = select_uncorrelated_features(df, candidates=("a", "b", "c"))
    assert kept == ["a", "c"]
    assert dropped[0]["feature"] == "b" and dropped[0]["correlated_with"] == "a"


def test_sql_select_body_strips_comments_and_semicolon() -> None:
    body = sql_select_body("-- header\nSELECT 1 AS x\nFROM t;\n")
    assert body == "SELECT 1 AS x\nFROM t"
