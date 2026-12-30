"""Question 5: day-28 early-warning model (Spark ML) with a strict temporal 2013 -> 2014 split.

Leakage rules enforced here:
  - Every behavioral feature is computed only from VLE days <= 28 and assessment submissions with
    date_submitted <= 28. Full-term columns of fact_student_course and the 60-day
    student_profiles table are never used.
  - final_result is used only for the label; date_unregistration only for the day-28 cohort rule.
  - Imputation, scaling, model selection, decision threshold and risk-level cut-offs are fitted on
    2013 presentations only. 2014 presentations are scored once at the end.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.feature import Imputer, StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from scipy.stats import rankdata, spearmanr

EW_CUTOFF_DAY: int = 28
KEYS: list[str] = ["code_module", "code_presentation", "id_student"]
AT_RISK_RESULTS: tuple[str, ...] = ("Fail", "Withdrawn")
TRAIN_YEAR: str = "2013"
TEST_YEAR: str = "2014"
N_FOLDS: int = 5
SEED: int = 42
TOP_CAPACITY_SHARE: float = 0.20
GBT_MIN_AUC_GAIN: float = 0.01
CORRELATION_DROP_THRESHOLD: float = 0.70
NO_ACTIVITY_DAYS_SINCE: int = 56  # 2 x 28: fixed value for students with no VLE activity <= 28

# Candidate features in priority order (earlier = kept when a correlated pair is found).
# Already removed by design (see docs/early-warning-findings.md):
#   active_days_w1_2 / w3_4 / trend / pre-course days (parts or differences of active_days_28),
#   log_total_clicks_28 (= active_days x clicks per day), log_clicks_w3_4 (part of total),
#   has_any_vle_activity_28 (= active_days_28 > 0), has_submitted_assessment_28 / has_score_28
#   (= submitted_assessments_28 > 0), date_registration_missing (7 rows), late_submissions_28
#   (DDD 2013B CMA recording artifact), max_inactivity_gap_28 (overlaps recency/active days),
#   module_presentation_length and has_assessment_due_by_28 (course-level module proxies).
CANDIDATE_FEATURES: tuple[str, ...] = (
    "active_days_28",
    "missed_due_assessment_28",
    "submitted_assessments_28",
    "mean_score_28",
    "days_since_last_activity_28",
    "log_clicks_per_active_day_28",
    "distinct_activity_types_28",
    "share_oucontent_28",
    "share_forumng_28",
    "share_quiz_28",
    "has_banked_assessment_28",
    "num_of_prev_attempts",
    "studied_credits",
    "date_registration",
    "is_february_presentation",
)
IMPUTED_FEATURES: tuple[str, ...] = ("mean_score_28", "date_registration")
SCORE_FEATURE: str = "mean_score_28"

METHOD_LABELS: dict[str, str] = {
    "dummy": "Baseline (All At-Risk)",
    "single_rule": "Single Rule (Active Days)",
    "logistic_regression": "Logistic Regression",
    "gbt": "GBTClassifier",
    "selected_no_score": "Selected Model (No Score)",
}


# --------------------------------------------------------------------------------------------
# Cohort and features
# --------------------------------------------------------------------------------------------


def build_cohort_28(
    student_info_df: DataFrame,
    student_registration_df: DataFrame,
    cutoff_day: int = EW_CUTOFF_DAY,
) -> DataFrame:
    """Classify every registration as in/out of the day-28 enrolled cohort.

    Excluded: unregistered on or before day 28, Withdrawn with unknown unregistration day,
    and registrations created after day 28.
    """
    base = student_info_df.select(
        *KEYS, "num_of_prev_attempts", "studied_credits", "final_result"
    ).join(
        student_registration_df.select(*KEYS, "date_registration", "date_unregistration"),
        on=KEYS,
        how="left",
    )
    status = (
        F.when(
            F.col("date_unregistration").isNotNull()
            & (F.col("date_unregistration") <= F.lit(cutoff_day)),
            F.lit("excluded_unregistered_le_28"),
        )
        .when(
            (F.col("final_result") == "Withdrawn") & F.col("date_unregistration").isNull(),
            F.lit("excluded_withdrawn_null_unreg"),
        )
        .when(
            F.col("date_registration").isNotNull()
            & (F.col("date_registration") > F.lit(cutoff_day)),
            F.lit("excluded_registered_after_28"),
        )
        .otherwise(F.lit("included_enrolled_at_28"))
    )
    return base.withColumn("cohort_status", status)


def build_features_28(
    cohort_df: DataFrame,
    assessments_df: DataFrame,
    student_assessment_df: DataFrame,
    fact_daily_activity_df: DataFrame,
    dim_activity_type_df: DataFrame,
    cutoff_day: int = EW_CUTOFF_DAY,
) -> DataFrame:
    """Build day-28 features for the included cohort. The output never contains final_result."""
    cohort = cohort_df.filter(F.col("cohort_status") == "included_enrolled_at_28").select(
        *KEYS, "num_of_prev_attempts", "studied_credits", "date_registration"
    )

    # --- VLE activity up to day 28 (pre-course negative days included) ---
    daily = (
        fact_daily_activity_df.filter(F.col("date") <= F.lit(cutoff_day))
        .join(F.broadcast(dim_activity_type_df), on="activity_type_id", how="inner")
        .join(cohort.select(*KEYS), on=KEYS, how="inner")
    )

    def _clicks_of(activity: str) -> F.Column:
        return F.sum(
            F.when(F.col("activity_type") == activity, F.col("total_clicks")).otherwise(0)
        )

    vle = daily.groupBy(*KEYS).agg(
        F.countDistinct("date").cast("int").alias("active_days_28"),
        F.sum("total_clicks").cast("long").alias("total_clicks_28"),
        F.countDistinct("activity_type_id").cast("int").alias("distinct_activity_types_28"),
        F.max("date").cast("int").alias("last_active_day_28"),
        _clicks_of("oucontent").cast("long").alias("clicks_oucontent_28"),
        _clicks_of("forumng").cast("long").alias("clicks_forumng_28"),
        _clicks_of("quiz").cast("long").alias("clicks_quiz_28"),
    )

    # --- Assessments submitted up to day 28 ---
    sa = student_assessment_df.join(
        assessments_df.select(
            "id_assessment",
            "code_module",
            "code_presentation",
            "assessment_type",
            F.col("date").alias("due_date"),
        ),
        on="id_assessment",
        how="inner",
    ).filter(F.col("date_submitted").isNotNull() & (F.col("date_submitted") <= F.lit(cutoff_day)))

    non_banked = sa.filter(F.coalesce(F.col("is_banked"), F.lit(0)) == 0)
    submitted = non_banked.groupBy(*KEYS).agg(
        F.count("*").cast("int").alias("submitted_assessments_28"),
        F.avg(F.col("score").cast("double")).alias("mean_score_28"),
    )
    banked = (
        sa.filter(F.col("is_banked") == 1)
        .groupBy(*KEYS)
        .agg(F.lit(1).alias("has_banked_assessment_28"))
    )

    # Planned non-Exam assessments due on or before day 28 without any submission by day 28.
    due_by_cutoff = assessments_df.filter(
        (F.col("assessment_type") != "Exam")
        & F.col("date").isNotNull()
        & (F.col("date") <= F.lit(cutoff_day))
    ).select("code_module", "code_presentation", "id_assessment")
    expected = cohort.select(*KEYS).join(
        due_by_cutoff, on=["code_module", "code_presentation"], how="inner"
    )
    delivered = sa.select("id_assessment", "id_student").distinct().withColumn(
        "delivered", F.lit(1)
    )
    missed = (
        expected.join(delivered, on=["id_assessment", "id_student"], how="left")
        .groupBy(*KEYS)
        .agg(
            F.max(F.when(F.col("delivered").isNull(), 1).otherwise(0)).alias(
                "missed_due_assessment_28"
            )
        )
    )

    joined = (
        cohort.join(vle, on=KEYS, how="left")
        .join(submitted, on=KEYS, how="left")
        .join(banked, on=KEYS, how="left")
        .join(missed, on=KEYS, how="left")
        .fillna(
            {
                "active_days_28": 0,
                "total_clicks_28": 0,
                "distinct_activity_types_28": 0,
                "clicks_oucontent_28": 0,
                "clicks_forumng_28": 0,
                "clicks_quiz_28": 0,
                "submitted_assessments_28": 0,
                "has_banked_assessment_28": 0,
                "missed_due_assessment_28": 0,
            }
        )
    )

    total = F.col("total_clicks_28").cast("double")

    def _share(col_name: str) -> F.Column:
        return F.when(total > 0, F.col(col_name).cast("double") / total).otherwise(F.lit(0.0))

    return joined.select(
        *KEYS,
        F.col("active_days_28").cast("int"),
        F.col("total_clicks_28").cast("long"),
        F.col("missed_due_assessment_28").cast("int"),
        F.col("submitted_assessments_28").cast("int"),
        F.col("mean_score_28").cast("double"),
        F.when(
            F.col("last_active_day_28").isNull(), F.lit(NO_ACTIVITY_DAYS_SINCE)
        )
        .otherwise(
            F.least(F.lit(cutoff_day) - F.col("last_active_day_28"), F.lit(NO_ACTIVITY_DAYS_SINCE))
        )
        .cast("int")
        .alias("days_since_last_activity_28"),
        F.log1p(
            F.when(
                F.col("active_days_28") > 0, total / F.col("active_days_28").cast("double")
            ).otherwise(F.lit(0.0))
        ).alias("log_clicks_per_active_day_28"),
        F.col("distinct_activity_types_28").cast("int"),
        _share("clicks_oucontent_28").alias("share_oucontent_28"),
        _share("clicks_forumng_28").alias("share_forumng_28"),
        _share("clicks_quiz_28").alias("share_quiz_28"),
        F.col("has_banked_assessment_28").cast("int"),
        F.col("num_of_prev_attempts").cast("int"),
        F.col("studied_credits").cast("int"),
        F.col("date_registration").cast("double"),
        F.col("code_presentation").endswith("B").cast("int").alias("is_february_presentation"),
    )


def attach_labels(features_df: DataFrame, student_info_df: DataFrame) -> DataFrame:
    """Join the binary target (Fail/Withdrawn = 1) and split assignment to day-28 features."""
    labels = student_info_df.select(
        *KEYS,
        "final_result",
        F.col("final_result").isin(*AT_RISK_RESULTS).cast("int").alias("label"),
    )
    return (
        features_df.join(labels, on=KEYS, how="inner")
        .withColumn(
            "split",
            F.when(F.col("code_presentation").startswith(TRAIN_YEAR), F.lit("train")).otherwise(
                F.lit("test")
            ),
        )
        .withColumn("fold", F.pmod(F.xxhash64("id_student"), F.lit(N_FOLDS)).cast("int"))
    )


def select_uncorrelated_features(
    train_pd: pd.DataFrame,
    candidates: tuple[str, ...] = CANDIDATE_FEATURES,
    threshold: float = CORRELATION_DROP_THRESHOLD,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Greedy priority-order selection on 2013 data: drop a feature if |Spearman| >= threshold
    with an already-kept feature. Returns kept features and the drop log."""
    kept: list[str] = []
    dropped: list[dict[str, Any]] = []
    for feat in candidates:
        x = train_pd[feat]
        worst: tuple[str, float] | None = None
        for k in kept:
            mask = x.notna() & train_pd[k].notna()
            rho = float(spearmanr(x[mask], train_pd.loc[mask, k]).statistic)
            if not math.isnan(rho) and abs(rho) >= threshold and (
                worst is None or abs(rho) > abs(worst[1])
            ):
                worst = (k, rho)
        if worst is None:
            kept.append(feat)
        else:
            dropped.append({"feature": feat, "correlated_with": worst[0], "spearman": worst[1]})
    return kept, dropped


# --------------------------------------------------------------------------------------------
# Metrics (numpy, deterministic)
# --------------------------------------------------------------------------------------------


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney rank statistic (ties receive average ranks)."""
    y = np.asarray(y).astype(int)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    """PR-AUC as tie-safe average precision (evaluates at distinct score thresholds)."""
    y = np.asarray(y).astype(int)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    score = np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="mergesort")
    s_sorted = score[order]
    y_sorted = y[order]
    last_of_group = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    cum_tp = np.cumsum(y_sorted)[last_of_group]
    cum_n = np.arange(1, len(y) + 1)[last_of_group]
    prev_tp = np.r_[0, cum_tp[:-1]]
    delta_recall = (cum_tp - prev_tp) / n_pos
    precision = cum_tp / cum_n
    return float(np.sum(delta_recall * precision))


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """Return (threshold, F1) maximizing F1 for the rule `score >= threshold`."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="mergesort")
    s_sorted = score[order]
    tp = np.cumsum(y[order])
    fp = np.arange(1, len(y) + 1) - tp
    # Evaluate only at the last index of each tied score group.
    last_of_group = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    tp, fp, thresholds = tp[last_of_group], fp[last_of_group], s_sorted[last_of_group]
    fn = y.sum() - tp
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def top_share_mask(
    score: np.ndarray, share: float = TOP_CAPACITY_SHARE, tiebreak: np.ndarray | None = None
) -> np.ndarray:
    """Boolean mask of the top `share` (ceil) highest scores; ties broken by `tiebreak`."""
    score = np.asarray(score, dtype=float)
    n = len(score)
    k = math.ceil(share * n)
    tb = np.arange(n) if tiebreak is None else np.asarray(tiebreak)
    order = np.lexsort((tb, -score))
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    return mask


def top_share_expected_hits(
    y: np.ndarray, score: np.ndarray, share: float = TOP_CAPACITY_SHARE
) -> tuple[int, float]:
    """Return (k, expected_positives) for the top `share` highest scores, unbiased across ties.

    Rows strictly above the boundary score are included in full; rows tied at the boundary
    contribute their exact group positive rate so tie-breaking order never biases metrics.
    """
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    n = len(y)
    if n == 0:
        return 0, 0.0
    k = math.ceil(share * n)
    order = np.argsort(-score, kind="mergesort")
    s_sorted = score[order]
    y_sorted = y[order]
    cut_score = s_sorted[k - 1]
    above = s_sorted > cut_score
    at_cut = s_sorted == cut_score
    n_above = int(above.sum())
    rem = k - n_above
    n_tie = int(at_cut.sum())
    hits = float(y_sorted[above].sum()) + rem * (float(y_sorted[at_cut].sum()) / n_tie)
    return k, hits


def evaluate_predictions(
    y: np.ndarray,
    score: np.ndarray,
    threshold: float | None,
    top_share: float = TOP_CAPACITY_SHARE,
) -> dict[str, Any]:
    """Threshold metrics plus tie-unbiased top-capacity precision/recall."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    pred = np.ones_like(y) if threshold is None else (score >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    top_k, top_hits = top_share_expected_hits(y, score, top_share)
    n_pos = int(y.sum())
    return {
        "n": int(len(y)),
        "n_at_risk": n_pos,
        "base_rate": float(y.mean()) if len(y) else float("nan"),
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "alert_rate": float(pred.mean()) if len(y) else float("nan"),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc(y, score),
        "pr_auc": average_precision(y, score),
        "top20_n": top_k,
        "top20_true_at_risk": int(round(top_hits)),
        "top20_precision": top_hits / top_k if top_k else float("nan"),
        "top20_recall": top_hits / n_pos if n_pos else float("nan"),
    }


def select_model(
    lr_cv_auc: float, gbt_cv_auc: float, min_gain: float = GBT_MIN_AUC_GAIN
) -> str:
    """Pre-specified rule: GBT only if its 2013 CV ROC-AUC beats LR by >= min_gain."""
    return "gbt" if gbt_cv_auc - lr_cv_auc >= min_gain - 1e-12 else "logistic_regression"


def assign_risk_level(prob: np.ndarray, medium_cut: float, high_cut: float) -> np.ndarray:
    """Low < medium_cut <= Medium < high_cut <= High (cut-offs fixed on 2013 OOF scores)."""
    prob = np.asarray(prob, dtype=float)
    return np.where(prob >= high_cut, "High", np.where(prob >= medium_cut, "Medium", "Low"))


# --------------------------------------------------------------------------------------------
# Spark ML training
# --------------------------------------------------------------------------------------------


def build_pipeline(model_name: str, feature_cols: list[str]) -> Pipeline:
    """Imputer (median, fitted on training rows only) -> assembler -> model."""
    to_impute = [c for c in IMPUTED_FEATURES if c in feature_cols]
    imputed_names = {c: f"{c}__imp" for c in to_impute}
    stages: list[Any] = []
    if to_impute:
        stages.append(
            Imputer(
                inputCols=to_impute,
                outputCols=[imputed_names[c] for c in to_impute],
                strategy="median",
            )
        )
    assembled = [imputed_names.get(c, c) for c in feature_cols]
    stages.append(VectorAssembler(inputCols=assembled, outputCol="raw_features"))
    if model_name == "logistic_regression":
        stages.append(
            StandardScaler(inputCol="raw_features", outputCol="features", withMean=True)
        )
        stages.append(
            LogisticRegression(
                featuresCol="features",
                labelCol="label",
                maxIter=100,
                regParam=0.01,
                elasticNetParam=0.0,
            )
        )
    elif model_name == "gbt":
        stages.append(
            GBTClassifier(
                featuresCol="raw_features",
                labelCol="label",
                maxDepth=4,
                maxIter=40,
                stepSize=0.1,
                seed=SEED,
            )
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return Pipeline(stages=stages)


def _fit_predict(
    model_name: str, feature_cols: list[str], train_df: DataFrame, score_df: DataFrame
) -> pd.DataFrame:
    model = build_pipeline(model_name, feature_cols).fit(train_df)
    return (
        model.transform(score_df)
        .select(*KEYS, "label", vector_to_array("probability")[1].alias("prob"))
        .toPandas()
    )


def cross_validate(
    model_name: str, feature_cols: list[str], train_df: DataFrame, n_folds: int = N_FOLDS
) -> tuple[list[float], pd.DataFrame]:
    """Student-grouped K-fold CV on 2013 data; returns fold AUCs and out-of-fold predictions."""
    fold_aucs: list[float] = []
    oof_parts: list[pd.DataFrame] = []
    for fold in range(n_folds):
        fit_df = train_df.filter(F.col("fold") != fold)
        val_df = train_df.filter(F.col("fold") == fold)
        pred = _fit_predict(model_name, feature_cols, fit_df, val_df)
        fold_aucs.append(roc_auc(pred["label"].to_numpy(), pred["prob"].to_numpy()))
        oof_parts.append(pred)
    return fold_aucs, pd.concat(oof_parts, ignore_index=True)


def _slices(test_pd: pd.DataFrame, seen_modules: set[str]) -> dict[str, np.ndarray]:
    seen = test_pd["code_module"].isin(seen_modules).to_numpy()
    return {
        "2014 Total": np.ones(len(test_pd), dtype=bool),
        "2014B": (test_pd["code_presentation"] == "2014B").to_numpy(),
        "2014J": (test_pd["code_presentation"] == "2014J").to_numpy(),
        "Seen 6 Modules": seen,
        "Unseen Module (CCC)": ~seen,
    }


def run_early_warning(dataset_df: DataFrame) -> dict[str, Any]:
    """Run feature selection, CV model selection, thresholds and a single 2014 evaluation."""
    dataset_df = dataset_df.cache()
    train_df = dataset_df.filter(F.col("split") == "train").cache()
    test_df = dataset_df.filter(F.col("split") == "test").cache()
    train_pd = train_df.toPandas()

    # 1. Feature selection (2013 only).
    features, dropped = select_uncorrelated_features(train_pd)
    features_no_score = [f for f in features if f != SCORE_FEATURE]

    # 2. Student-grouped 5-fold CV on 2013 for LR and GBT, then the pre-specified rule.
    lr_aucs, lr_oof = cross_validate("logistic_regression", features, train_df)
    gbt_aucs, gbt_oof = cross_validate("gbt", features, train_df)
    lr_cv, gbt_cv = float(np.mean(lr_aucs)), float(np.mean(gbt_aucs))
    selected = select_model(lr_cv, gbt_cv)
    oof = {"logistic_regression": lr_oof, "gbt": gbt_oof}

    # Sensitivity model without the assessment score (same model family as the selected one).
    ns_aucs, ns_oof = cross_validate(selected, features_no_score, train_df)
    oof["selected_no_score"] = ns_oof

    # 3. Thresholds and risk-level cut-offs from 2013 out-of-fold predictions only.
    thresholds = {
        name: best_f1_threshold(df["label"].to_numpy(), df["prob"].to_numpy())
        for name, df in oof.items()
    }
    rule_t, rule_f1 = best_f1_threshold(
        train_pd["label"].to_numpy(), -train_pd["active_days_28"].to_numpy(dtype=float)
    )
    selected_oof = oof[selected]["prob"].to_numpy()
    medium_cut = float(np.quantile(selected_oof, 0.50))
    high_cut = float(np.quantile(selected_oof, 1.0 - TOP_CAPACITY_SHARE))

    # 4. Fit on all 2013 and score 2014 exactly once.
    test_scores: dict[str, pd.DataFrame] = {}
    for name, cols, family in (
        ("logistic_regression", features, "logistic_regression"),
        ("gbt", features, "gbt"),
        ("selected_no_score", features_no_score, selected),
    ):
        test_scores[name] = _fit_predict(family, cols, train_df, test_df)

    test_pd = test_df.toPandas().merge(
        test_scores[selected][[*KEYS, "prob"]], on=KEYS, how="inner"
    )
    seen_modules = set(train_pd["code_module"].unique())
    train_students = set(train_pd["id_student"].unique())
    test_pd["is_unseen_module_2014"] = ~test_pd["code_module"].isin(seen_modules)
    test_pd["is_returning_student"] = test_pd["id_student"].isin(train_students)
    y_test = test_pd["label"].to_numpy()

    method_scores: dict[str, tuple[np.ndarray, float | None]] = {
        "dummy": (np.zeros(len(test_pd)), None),
        "single_rule": (-test_pd["active_days_28"].to_numpy(dtype=float), rule_t),
    }
    for name in ("logistic_regression", "gbt", "selected_no_score"):
        aligned = test_pd[KEYS].merge(test_scores[name], on=KEYS, how="left")
        method_scores[name] = (aligned["prob"].to_numpy(), thresholds[name][0])

    method_labels = {
        **METHOD_LABELS,
        "single_rule": f"Single Rule (Active Days <= {int(-rule_t)})",
    }
    slices = _slices(test_pd, seen_modules)
    slices_extra = {
        "Returning Students": test_pd["is_returning_student"].to_numpy(),
        "New Students": ~test_pd["is_returning_student"].to_numpy(),
    }
    metric_rows = []
    for method, (score, thr) in method_scores.items():
        for slice_name, mask in {**slices, **slices_extra}.items():
            m = evaluate_predictions(y_test[mask], score[mask], thr)
            metric_rows.append(
                {
                    "method": method,
                    "method_label": method_labels[method],
                    "is_selected_model": method == selected,
                    "slice": slice_name,
                    "is_main_slice": slice_name in slices,
                    **m,
                }
            )
    metrics = pd.DataFrame(metric_rows)

    # 5. Row-level predictions of the selected model for Power BI.
    prob = test_pd["prob"].to_numpy()
    pred = (prob >= thresholds[selected][0]).astype(int)
    test_pd["risk_probability"] = prob
    test_pd["predicted_at_risk"] = pred
    test_pd["risk_level"] = assign_risk_level(prob, medium_cut, high_cut)
    test_pd["outcome_class"] = np.select(
        [(pred == 1) & (y_test == 1), (pred == 1) & (y_test == 0), (pred == 0) & (y_test == 1)],
        ["TP", "FP", "FN"],
        default="TN",
    )
    test_pd["in_top20_of_presentation"] = False
    for _, idx in test_pd.groupby("code_presentation").groups.items():
        sub = test_pd.loc[idx]
        mask = top_share_mask(sub["prob"].to_numpy(), tiebreak=sub["id_student"].to_numpy())
        test_pd.loc[idx[mask], "in_top20_of_presentation"] = True

    lr_coefs = None
    if selected == "logistic_regression":
        lr_model = build_pipeline("logistic_regression", features).fit(train_df)
        coefs = lr_model.stages[-1].coefficients.toArray()
        lr_coefs = sorted(
            zip(features, coefs.tolist(), strict=True), key=lambda kv: -abs(kv[1])
        )

    train_df.unpersist()
    test_df.unpersist()
    dataset_df.unpersist()

    return {
        "features": features,
        "dropped_by_correlation": dropped,
        "features_no_score": features_no_score,
        "cv": {
            "logistic_regression": {"fold_auc": lr_aucs, "mean_auc": lr_cv},
            "gbt": {"fold_auc": gbt_aucs, "mean_auc": gbt_cv},
            "selected_no_score": {"fold_auc": ns_aucs, "mean_auc": float(np.mean(ns_aucs))},
            "gbt_minus_lr": gbt_cv - lr_cv,
        },
        "selected_model": selected,
        "thresholds": {k: {"threshold": v[0], "oof_f1": v[1]} for k, v in thresholds.items()},
        "single_rule": {"max_active_days": -rule_t, "train_f1": rule_f1},
        "risk_cutoffs": {"medium_from": medium_cut, "high_from": high_cut},
        "train_summary": {
            "n": int(len(train_pd)),
            "at_risk": int(train_pd["label"].sum()),
            "unique_students": int(train_pd["id_student"].nunique()),
        },
        "test_summary": {
            "n": int(len(test_pd)),
            "at_risk": int(y_test.sum()),
            "unique_students": int(test_pd["id_student"].nunique()),
            "returning_students": int(
                test_pd.loc[test_pd["is_returning_student"], "id_student"].nunique()
            ),
            "returning_rows": int(test_pd["is_returning_student"].sum()),
            "unseen_module_rows": int(test_pd["is_unseen_module_2014"].sum()),
        },
        "lr_coefficients": lr_coefs,
        "metrics": metrics,
        "predictions": test_pd,
    }
