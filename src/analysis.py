"""Statistical analysis, hypothesis testing, sensitivity checks, and SQL-Spark verification."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg2
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from scipy import stats

from src.load import PostgresConfig
from src.transform import MAJOR_ACTIVITY_TYPES

CUTOFF_DAY = 60
ALPHA = 0.05

RESOURCE_GROUPS: tuple[str, ...] = (*MAJOR_ACTIVITY_TYPES, "other")

Q1_GROUP_ORDER: tuple[str, ...] = (
    "High Frequency / High Volume",
    "High Frequency / Low Volume",
    "Low Frequency / High Volume",
    "Low Frequency / Low Volume",
)

ORDINAL_OUTCOME_MAP: dict[str, int] = {
    "Withdrawn": 0,
    "Fail": 1,
    "Pass": 2,
    "Distinction": 3,
}


def _connect_pg(config: PostgresConfig) -> psycopg2.extensions.connection:
    return psycopg2.connect(
        host=config.host,
        port=config.port,
        dbname=config.database,
        user=config.user,
        password=config.password,
    )


def run_sql_query(config: PostgresConfig, query: str) -> pd.DataFrame:
    """Execute a SELECT query on PostgreSQL and return a DataFrame without SQLAlchemy."""
    with _connect_pg(config) as conn, conn.cursor() as cur:
        cur.execute(query)
        columns = [desc[0] for desc in cur.description]
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=columns)


def run_sql_file(config: PostgresConfig, sql_path: Path) -> pd.DataFrame:
    """Execute a .sql file on PostgreSQL and return the result as a DataFrame."""
    return run_sql_query(config, sql_path.read_text(encoding="utf-8"))


def assign_cohort_60(df: pd.DataFrame, cutoff_day: int = CUTOFF_DAY) -> pd.DataFrame:
    """Classify registrations into the enrolled cohort vs. explicit exclusion categories."""
    out = df.copy()
    unreg = out["date_unregistration"]
    is_withdrawn = out["final_result"] == "Withdrawn"

    conditions = [
        unreg.notna() & (unreg <= cutoff_day),
        is_withdrawn & unreg.isna(),
    ]
    choices = [
        "excluded_unregistered_le_60",
        "excluded_withdrawn_null_unreg",
    ]
    out["cohort_status"] = np.select(conditions, choices, default="included_enrolled_at_60")
    out["is_passed"] = out["final_result"].isin(["Pass", "Distinction"]).astype(int)
    return out


def select_earliest_student_registration(df: pd.DataFrame) -> pd.DataFrame:
    """Select one deterministic registration per id_student (earliest presentation, then module)."""
    return (
        df.sort_values(["code_presentation", "code_module", "id_student"])
        .drop_duplicates(subset=["id_student"], keep="first")
        .reset_index(drop=True)
    )


def classify_q1_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Assign Q1 2x2 consistency-vs-volume groups using within-course-presentation medians."""
    out = df.copy()
    medians = (
        out.groupby(["code_module", "code_presentation"], as_index=False)
        .agg(
            median_active_days_60=("active_days_60", "median"),
            median_total_clicks_60=("total_clicks_60", "median"),
        )
    )
    out = out.merge(medians, on=["code_module", "code_presentation"], how="left")

    high_freq = out["active_days_60"] >= out["median_active_days_60"]
    high_vol = out["total_clicks_60"] >= out["median_total_clicks_60"]

    out["behavior_group"] = np.select(
        [
            high_freq & high_vol,
            high_freq & ~high_vol,
            ~high_freq & high_vol,
        ],
        [
            "High Frequency / High Volume",
            "High Frequency / Low Volume",
            "Low Frequency / High Volume",
        ],
        default="Low Frequency / Low Volume",
    )
    return out


def holm_bonferroni_adjust(p_values: list[float] | np.ndarray) -> list[float]:
    """Compute step-down Holm-Bonferroni adjusted p-values."""
    p_arr = np.asarray(p_values, dtype=float)
    m = len(p_arr)
    if m == 0:
        return []
    order = np.argsort(p_arr)
    adjusted_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_arr[idx]
        running_max = max(running_max, val)
        adjusted_sorted[rank] = min(1.0, running_max)
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def compute_two_by_two_stats(
    a_pass: int,
    a_fail: int,
    b_pass: int,
    b_fail: int,
) -> dict[str, Any]:
    """Compute chi-square (or Fisher exact), pass-rate delta, OR with 95% CI, and Cramer's V."""
    table = np.array([[a_pass, a_fail], [b_pass, b_fail]], dtype=float)
    n_a = int(a_pass + a_fail)
    n_b = int(b_pass + b_fail)
    n_total = n_a + n_b
    rate_a = a_pass / n_a if n_a > 0 else float("nan")
    rate_b = b_pass / n_b if n_b > 0 else float("nan")

    if n_a == 0 or n_b == 0 or (a_pass + b_pass) == 0 or (a_fail + b_fail) == 0:
        return {
            "test_name": "degenerate",
            "n_a": n_a,
            "n_b": n_b,
            "pass_rate_a_pct": round(rate_a * 100.0, 2) if n_a > 0 else float("nan"),
            "pass_rate_b_pct": round(rate_b * 100.0, 2) if n_b > 0 else float("nan"),
            "diff_pp": round((rate_a - rate_b) * 100.0, 2)
            if (n_a > 0 and n_b > 0)
            else float("nan"),
            "chi2": float("nan"),
            "p_value": float("nan"),
            "odds_ratio": float("nan"),
            "or_ci_low": float("nan"),
            "or_ci_high": float("nan"),
            "cramers_v": float("nan"),
        }

    chi2, p_chi2, _, expected = stats.chi2_contingency(table, correction=False)
    if expected.min() < 5.0:
        _, p_val = stats.fisher_exact(table)
        test_name = "Fisher exact"
    else:
        p_val = float(p_chi2)
        test_name = "Pearson chi-square"

    # Woolf log-OR CI; apply +0.5 Haldane-Anscombe only when any cell is zero.
    a, b, c, d = float(a_pass), float(a_fail), float(b_pass), float(b_fail)
    if min(a, b, c, d) == 0.0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    odds_ratio = (a * d) / (b * c)
    se_log_or = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    ci_low = math.exp(math.log(odds_ratio) - 1.96 * se_log_or)
    ci_high = math.exp(math.log(odds_ratio) + 1.96 * se_log_or)
    cramers_v = math.sqrt(float(chi2) / n_total) if n_total > 0 else float("nan")

    return {
        "test_name": test_name,
        "n_a": n_a,
        "n_b": n_b,
        "pass_rate_a_pct": round(rate_a * 100.0, 2),
        "pass_rate_b_pct": round(rate_b * 100.0, 2),
        "diff_pp": round((rate_a - rate_b) * 100.0, 2),
        "chi2": float(chi2),
        "p_value": float(p_val),
        "odds_ratio": float(odds_ratio),
        "or_ci_low": float(ci_low),
        "or_ci_high": float(ci_high),
        "cramers_v": float(cramers_v),
    }


def compute_cmh_test(
    df: pd.DataFrame,
    group_col: str,
    pos_group: Any,
    neg_group: Any,
    outcome_col: str = "is_passed",
    strata_cols: tuple[str, ...] = ("code_module", "code_presentation"),
) -> dict[str, Any]:
    """Compute Cochran-Mantel-Haenszel stratified chi-square and common OR with RBG 95% CI."""
    sub = df[df[group_col].isin([pos_group, neg_group])]
    num_sum = 0.0
    var_sum = 0.0
    r_sum = 0.0
    s_sum = 0.0
    pr_sum = 0.0
    ps_qr_sum = 0.0
    qs_sum = 0.0
    strata_used = 0
    pos_higher_count = 0
    neg_higher_count = 0
    tied_count = 0

    for _, stratum in sub.groupby(list(strata_cols)):
        pos_df = stratum[stratum[group_col] == pos_group]
        neg_df = stratum[stratum[group_col] == neg_group]
        a = float((pos_df[outcome_col] == 1).sum())
        b = float((pos_df[outcome_col] == 0).sum())
        c = float((neg_df[outcome_col] == 1).sum())
        d = float((neg_df[outcome_col] == 0).sum())
        n = a + b + c + d
        n1 = a + b
        n2 = c + d
        m1 = a + c
        m2 = b + d

        if n1 > 0 and n2 > 0:
            r_pos = a / n1
            r_neg = c / n2
            if r_pos > r_neg:
                pos_higher_count += 1
            elif r_pos < r_neg:
                neg_higher_count += 1
            else:
                tied_count += 1

        if n <= 1 or n1 == 0 or n2 == 0 or m1 == 0 or m2 == 0:
            continue

        strata_used += 1
        expected_a = (n1 * m1) / n
        var_a = (n1 * n2 * m1 * m2) / (n * n * (n - 1.0))
        num_sum += a - expected_a
        var_sum += var_a

        rk = (a * d) / n
        sk = (b * c) / n
        pk = (a + d) / n
        qk = (b + c) / n
        r_sum += rk
        s_sum += sk
        pr_sum += pk * rk
        ps_qr_sum += pk * sk + qk * rk
        qs_sum += qk * sk

    if var_sum <= 0.0 or s_sum <= 0.0 or r_sum <= 0.0:
        return {
            "strata_used": strata_used,
            "cmh_stat": float("nan"),
            "p_value": float("nan"),
            "common_or": float("nan"),
            "or_ci_low": float("nan"),
            "or_ci_high": float("nan"),
            "strata_pos_higher": pos_higher_count,
            "strata_neg_higher": neg_higher_count,
            "strata_tied": tied_count,
        }

    cmh_stat = (num_sum * num_sum) / var_sum
    p_value = float(stats.chi2.sf(cmh_stat, df=1))
    common_or = r_sum / s_sum
    # Robins-Breslow-Greenland variance estimator for log(OR_MH)
    var_log_or = (
        pr_sum / (2.0 * r_sum * r_sum)
        + ps_qr_sum / (2.0 * r_sum * s_sum)
        + qs_sum / (2.0 * s_sum * s_sum)
    )
    se_log_or = math.sqrt(max(var_log_or, 0.0))
    ci_low = math.exp(math.log(common_or) - 1.96 * se_log_or)
    ci_high = math.exp(math.log(common_or) + 1.96 * se_log_or)

    return {
        "strata_used": strata_used,
        "cmh_stat": float(cmh_stat),
        "p_value": p_value,
        "common_or": float(common_or),
        "or_ci_low": float(ci_low),
        "or_ci_high": float(ci_high),
        "strata_pos_higher": pos_higher_count,
        "strata_neg_higher": neg_higher_count,
        "strata_tied": tied_count,
    }


def compute_mann_whitney_rank_biserial(
    x_pos: pd.Series | np.ndarray,
    x_neg: pd.Series | np.ndarray,
) -> dict[str, Any]:
    """Two-sided Mann-Whitney U test with rank-biserial correlation (+ when x_pos > x_neg)."""
    arr_pos = np.asarray(x_pos, dtype=float)
    arr_neg = np.asarray(x_neg, dtype=float)
    arr_pos = arr_pos[~np.isnan(arr_pos)]
    arr_neg = arr_neg[~np.isnan(arr_neg)]
    n1, n2 = len(arr_pos), len(arr_neg)
    if n1 == 0 or n2 == 0:
        return {
            "n_pos": n1,
            "n_neg": n2,
            "u_stat": float("nan"),
            "p_value": float("nan"),
            "rank_biserial": float("nan"),
            "median_pos": float("nan"),
            "median_neg": float("nan"),
            "iqr_pos": float("nan"),
            "iqr_neg": float("nan"),
        }

    res = stats.mannwhitneyu(arr_pos, arr_neg, alternative="two-sided")
    u_stat = float(res.statistic)
    rank_biserial = (2.0 * u_stat) / (n1 * n2) - 1.0
    q75_p, q25_p = np.percentile(arr_pos, [75, 25])
    q75_n, q25_n = np.percentile(arr_neg, [75, 25])

    return {
        "n_pos": n1,
        "n_neg": n2,
        "u_stat": u_stat,
        "p_value": float(res.pvalue),
        "rank_biserial": float(rank_biserial),
        "median_pos": float(np.median(arr_pos)),
        "median_neg": float(np.median(arr_neg)),
        "iqr_pos": float(q75_p - q25_p),
        "iqr_neg": float(q75_n - q25_n),
    }


def compute_chi_square_cramers_v(
    df: pd.DataFrame,
    row_col: str,
    col_col: str,
) -> dict[str, Any]:
    """Compute Pearson chi-square test and Cramer's V on a general RxC contingency table."""
    ct = pd.crosstab(df[row_col], df[col_col])
    chi2, p_val, dof, _ = stats.chi2_contingency(ct, correction=False)
    n = int(ct.to_numpy().sum())
    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    cramers_v = math.sqrt(float(chi2) / (n * min_dim)) if n > 0 and min_dim > 0 else float("nan")
    return {
        "n": n,
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p_val),
        "cramers_v": float(cramers_v),
    }


def compute_q1_analysis(q1_df: pd.DataFrame) -> dict[str, Any]:
    """Run Question 1 analysis (within-course medians, 2x2 test, CMH, single-student check)."""
    grouped = classify_q1_groups(q1_df)

    def _summarize(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
        rows = []
        total = len(frame)
        for label in Q1_GROUP_ORDER:
            g = frame[frame["behavior_group"] == label]
            n = len(g)
            passed = int(g["is_passed"].sum())
            rows.append(
                {
                    "behavior_group": label,
                    "n_registrations": n,
                    "pct_of_cohort": round(100.0 * n / total, 2) if total else 0.0,
                    "unique_students": int(g["id_student"].nunique()),
                    "passed_count": passed,
                    "pass_rate_pct": round(100.0 * passed / n, 2) if n else 0.0,
                    "median_active_days_60": float(g["active_days_60"].median()) if n else 0.0,
                    "median_total_clicks_60": float(g["total_clicks_60"].median()) if n else 0.0,
                }
            )
        summary_df = pd.DataFrame(rows)

        hf_lv = frame[frame["behavior_group"] == "High Frequency / Low Volume"]
        lf_hv = frame[frame["behavior_group"] == "Low Frequency / High Volume"]
        main_test = compute_two_by_two_stats(
            a_pass=int(hf_lv["is_passed"].sum()),
            a_fail=int((1 - hf_lv["is_passed"]).sum()),
            b_pass=int(lf_hv["is_passed"].sum()),
            b_fail=int((1 - lf_hv["is_passed"]).sum()),
        )
        cmh = compute_cmh_test(
            frame,
            group_col="behavior_group",
            pos_group="High Frequency / Low Volume",
            neg_group="Low Frequency / High Volume",
        )
        return summary_df, main_test, cmh

    summary_all, test_all, cmh_all = _summarize(grouped)

    # Single-student sensitivity: preserve original within-course group label, keep earliest reg.
    single_df = select_earliest_student_registration(grouped)
    summary_single, test_single, cmh_single = _summarize(single_df)

    return {
        "grouped_df": grouped,
        "summary_all": summary_all,
        "test_all": test_all,
        "cmh_all": cmh_all,
        "summary_single": summary_single,
        "test_single": test_single,
        "cmh_single": cmh_single,
    }


def compute_q2_analysis(q2_panel_df: pd.DataFrame) -> dict[str, Any]:
    """Run Question 2 resource usage tests (Mann-Whitney U + Holm-Bonferroni + rank-biserial)."""

    def _run_on(frame: pd.DataFrame) -> pd.DataFrame:
        records = []
        for resource in RESOURCE_GROUPS:
            sub = frame[frame["resource_group"] == resource]
            if sub.empty:
                continue
            pos = sub[sub["is_passed"] == 1]
            neg = sub[sub["is_passed"] == 0]
            mw_clicks = compute_mann_whitney_rank_biserial(pos["clicks_60"], neg["clicks_60"])
            mw_share = compute_mann_whitney_rank_biserial(
                pos["share_60"].dropna() * 100.0,
                neg["share_60"].dropna() * 100.0,
            )
            fail_sub = sub[sub["final_result"] == "Fail"]
            wd_sub = sub[sub["final_result"] == "Withdrawn"]
            records.append(
                {
                    "resource_group": resource,
                    "n_courses": int(
                        sub[["code_module", "code_presentation"]].drop_duplicates().shape[0]
                    ),
                    "n_passed": mw_clicks["n_pos"],
                    "n_not_passed": mw_clicks["n_neg"],
                    "median_clicks_passed": round(mw_clicks["median_pos"], 2),
                    "median_clicks_not_passed": round(mw_clicks["median_neg"], 2),
                    "median_clicks_fail": round(float(fail_sub["clicks_60"].median()), 2)
                    if len(fail_sub)
                    else float("nan"),
                    "median_clicks_withdrawn": round(float(wd_sub["clicks_60"].median()), 2)
                    if len(wd_sub)
                    else float("nan"),
                    "clicks_p_value": mw_clicks["p_value"],
                    "clicks_rank_biserial": round(mw_clicks["rank_biserial"], 4),
                    "n_passed_share": mw_share["n_pos"],
                    "n_not_passed_share": mw_share["n_neg"],
                    "median_share_passed_pct": round(mw_share["median_pos"], 2),
                    "median_share_not_passed_pct": round(mw_share["median_neg"], 2),
                    "mean_share_passed_pct": round(
                        float(pos["share_60"].dropna().mean() * 100.0), 2
                    )
                    if pos["share_60"].notna().any()
                    else float("nan"),
                    "mean_share_not_passed_pct": round(
                        float(neg["share_60"].dropna().mean() * 100.0), 2
                    )
                    if neg["share_60"].notna().any()
                    else float("nan"),
                    "share_p_value": mw_share["p_value"],
                    "share_rank_biserial": round(mw_share["rank_biserial"], 4),
                }
            )
        out = pd.DataFrame(records)
        if not out.empty:
            out["clicks_p_holm"] = holm_bonferroni_adjust(out["clicks_p_value"].to_numpy())
            out["share_p_holm"] = holm_bonferroni_adjust(out["share_p_value"].to_numpy())
            out = out.sort_values("clicks_rank_biserial", ascending=False).reset_index(drop=True)
        return out

    results_all = _run_on(q2_panel_df)

    # Keep earliest registration per student across cohort keys, then slice panel rows.
    student_keys = select_earliest_student_registration(
        q2_panel_df[["code_module", "code_presentation", "id_student"]].drop_duplicates()
    )
    single_panel = q2_panel_df.merge(
        student_keys,
        on=["code_module", "code_presentation", "id_student"],
        how="inner",
    )
    results_single = _run_on(single_panel)

    return {
        "results_all": results_all,
        "results_single": results_single,
    }


def compute_q3_analysis(
    q3_df: pd.DataFrame,
    first_due_dates_df: pd.DataFrame,
    cutoff_day: int = CUTOFF_DAY,
) -> dict[str, Any]:
    """Run Question 3 tests (first assessment score & lateness) + due>60 & single-student checks."""
    df = q3_df.merge(
        first_due_dates_df[["code_module", "code_presentation", "first_due_date"]],
        on=["code_module", "code_presentation"],
        how="left",
    )
    df["due_after_cutoff"] = df["first_due_date"] > cutoff_day
    df["outcome_ordinal"] = df["final_result"].map(ORDINAL_OUTCOME_MAP)

    def _run_subset(frame: pd.DataFrame) -> dict[str, Any]:
        is_banked = frame["first_assessment_banked"].astype(bool)
        is_submitted = frame["first_assessment_submitted"].astype(bool) & ~is_banked
        submitted = frame[is_submitted]
        banked = frame[is_banked]
        not_submitted = frame[~is_submitted & ~is_banked]

        # Q3a: Score (non-null score among submitted)
        scored = submitted[submitted["first_assessment_score"].notna()]
        pos_scores = scored[scored["is_passed"] == 1]["first_assessment_score"]
        neg_scores = scored[scored["is_passed"] == 0]["first_assessment_score"]
        mw_score = compute_mann_whitney_rank_biserial(pos_scores, neg_scores)
        spearman_res = stats.spearmanr(scored["first_assessment_score"], scored["outcome_ordinal"])

        # Q3b: Late submission (non-null lateness among submitted)
        timed = submitted[submitted["first_assessment_late"].notna()].copy()
        timed["late_group"] = np.where(
            timed["first_assessment_late"].astype(bool), "Late", "On Time"
        )
        on_time = timed[timed["late_group"] == "On Time"]
        late = timed[timed["late_group"] == "Late"]
        late_test = compute_two_by_two_stats(
            a_pass=int(on_time["is_passed"].sum()),
            a_fail=int((1 - on_time["is_passed"]).sum()),
            b_pass=int(late["is_passed"].sum()),
            b_fail=int((1 - late["is_passed"]).sum()),
        )
        late_cmh = compute_cmh_test(
            timed,
            group_col="late_group",
            pos_group="On Time",
            neg_group="Late",
        )

        # Diagnose crude OR vs. CMH OR gap (courses with 100% recorded late submissions).
        per_course = (
            timed.groupby(["code_module", "code_presentation"], as_index=False)
            .agg(
                n_sub=("is_passed", "size"),
                n_late=("first_assessment_late", lambda s: int(s.astype(bool).sum())),
                pass_rate_pct=("is_passed", lambda s: round(100.0 * float(s.mean()), 2)),
            )
        )
        per_course["late_pct"] = (100.0 * per_course["n_late"] / per_course["n_sub"]).round(2)
        all_late_keys = per_course[per_course["n_late"] == per_course["n_sub"]][
            ["code_module", "code_presentation"]
        ]
        all_late_set = set(map(tuple, all_late_keys.to_numpy()))
        is_all_late_course = timed.apply(
            lambda r: (r["code_module"], r["code_presentation"]) in all_late_set, axis=1
        )
        all_late_rows = timed[is_all_late_course]
        mixed_late_rows = timed[~is_all_late_course & timed["first_assessment_late"].astype(bool)]
        late_confounding = {
            "all_late_courses": [
                f"{m} {p}" for m, p in sorted(all_late_set)
            ],
            "all_late_course_rows": int(len(all_late_rows)),
            "all_late_course_pass_rate_pct": round(
                100.0 * float(all_late_rows["is_passed"].mean()), 2
            )
            if len(all_late_rows)
            else float("nan"),
            "mixed_course_late_rows": int(len(mixed_late_rows)),
            "mixed_course_late_pass_rate_pct": round(
                100.0 * float(mixed_late_rows["is_passed"].mean()), 2
            )
            if len(mixed_late_rows)
            else float("nan"),
        }

        # Score band breakdown for visualization
        bands = pd.cut(
            scored["first_assessment_score"],
            bins=[-0.01, 39.9999, 59.9999, 79.9999, 100.01],
            labels=["0-39", "40-59", "60-79", "80-100"],
        )
        band_summary = (
            scored.assign(score_band=bands)
            .groupby("score_band", observed=False)
            .agg(
                n=("is_passed", "size"),
                passed=("is_passed", "sum"),
                median_score=("first_assessment_score", "median"),
            )
            .reset_index()
        )
        band_summary["pass_rate_pct"] = (
            100.0 * band_summary["passed"] / band_summary["n"].replace(0, np.nan)
        ).round(2)

        return {
            "n_total": len(frame),
            "n_submitted": len(submitted),
            "n_banked": len(banked),
            "banked_pass_rate_pct": round(100.0 * float(banked["is_passed"].mean()), 2)
            if len(banked)
            else float("nan"),
            "n_not_submitted": len(not_submitted),
            "not_submitted_pass_rate_pct": round(
                100.0 * float(not_submitted["is_passed"].mean()), 2
            )
            if len(not_submitted)
            else float("nan"),
            "n_scored": len(scored),
            "n_submitted_null_score": int(submitted["first_assessment_score"].isna().sum()),
            "score_mw": mw_score,
            "score_median_diff": round(mw_score["median_pos"] - mw_score["median_neg"], 2),
            "spearman_rho": float(spearman_res.statistic),
            "spearman_p": float(spearman_res.pvalue),
            "late_test": late_test,
            "late_cmh": late_cmh,
            "late_confounding": late_confounding,
            "score_band_summary": band_summary,
        }

    due_after_courses = (
        first_due_dates_df[first_due_dates_df["first_due_date"] > cutoff_day]
        .sort_values(["code_module", "code_presentation"])
        .to_dict(orient="records")
    )
    affected_rows = int(df["due_after_cutoff"].sum())
    affected_submitted = int((df["due_after_cutoff"] & df["first_assessment_submitted"]).sum())

    all_res = _run_subset(df)
    excl_due_after_res = _run_subset(df[~df["due_after_cutoff"]])
    single_res = _run_subset(select_earliest_student_registration(df))

    return {
        "due_after_cutoff_courses": due_after_courses,
        "due_after_cutoff_affected_rows": affected_rows,
        "due_after_cutoff_affected_submitted": affected_submitted,
        "all": all_res,
        "excluding_due_after_60": excl_due_after_res,
        "single_student": single_res,
    }


def fetch_cohort_frames_from_postgres(
    config: PostgresConfig,
    cutoff_day: int = CUTOFF_DAY,
) -> dict[str, pd.DataFrame]:
    """Fetch row-level cohort datasets from PostgreSQL for Q1, Q2, and Q3 hypothesis tests."""
    q_base = f"""
        SELECT
            f.code_module,
            f.code_presentation,
            f.id_student,
            f.date_unregistration,
            f.final_result,
            CASE WHEN f.final_result IN ('Pass', 'Distinction') THEN 1 ELSE 0 END AS is_passed,
            f.first_assessment_submitted,
            f.first_assessment_banked,
            f.first_assessment_score,
            f.first_assessment_late,
            f.first_assessment_days_late,
            COALESCE(a.active_days_60, 0)::INTEGER AS active_days_60,
            COALESCE(a.total_clicks_60, 0)::INTEGER AS total_clicks_60
        FROM fact_student_course f
        LEFT JOIN (
            SELECT
                code_module,
                code_presentation,
                id_student,
                COUNT(DISTINCT date) AS active_days_60,
                SUM(total_clicks) AS total_clicks_60
            FROM fact_daily_activity
            WHERE date <= {int(cutoff_day)}
            GROUP BY code_module, code_presentation, id_student
        ) a
            ON a.code_module = f.code_module
           AND a.code_presentation = f.code_presentation
           AND a.id_student = f.id_student
        WHERE (f.date_unregistration IS NULL AND f.final_result <> 'Withdrawn')
           OR f.date_unregistration > {int(cutoff_day)}
    """

    q_resource_panel = f"""
        WITH cohort_60 AS (
            SELECT
                code_module,
                code_presentation,
                id_student,
                final_result,
                CASE WHEN final_result IN ('Pass', 'Distinction') THEN 1 ELSE 0 END AS is_passed
            FROM fact_student_course
            WHERE (date_unregistration IS NULL AND final_result <> 'Withdrawn')
               OR date_unregistration > {int(cutoff_day)}
        ),
        daily_bucketed AS (
            SELECT
                d.code_module,
                d.code_presentation,
                d.id_student,
                CASE
                    WHEN a.activity_type IN (
                        'oucontent', 'forumng', 'quiz', 'homepage',
                        'subpage', 'resource', 'ouwiki', 'url'
                    ) THEN a.activity_type
                    ELSE 'other'
                END AS resource_group,
                SUM(d.total_clicks)::INTEGER AS clicks_60
            FROM fact_daily_activity d
            INNER JOIN dim_activity_type a ON a.activity_type_id = d.activity_type_id
            INNER JOIN cohort_60 c
                ON c.code_module = d.code_module
               AND c.code_presentation = d.code_presentation
               AND c.id_student = d.id_student
            WHERE d.date <= {int(cutoff_day)}
            GROUP BY 1, 2, 3, 4
        ),
        course_avail AS (
            SELECT DISTINCT code_module, code_presentation, resource_group
            FROM daily_bucketed
            WHERE clicks_60 > 0
        ),
        totals AS (
            SELECT
                code_module,
                code_presentation,
                id_student,
                SUM(clicks_60)::INTEGER AS total_clicks_60
            FROM daily_bucketed
            GROUP BY 1, 2, 3
        )
        SELECT
            c.code_module,
            c.code_presentation,
            c.id_student,
            c.final_result,
            c.is_passed,
            ca.resource_group,
            COALESCE(db.clicks_60, 0)::INTEGER AS clicks_60,
            CASE
                WHEN COALESCE(t.total_clicks_60, 0) > 0
                    THEN COALESCE(db.clicks_60, 0)::DOUBLE PRECISION / t.total_clicks_60
                ELSE NULL
            END AS share_60
        FROM cohort_60 c
        INNER JOIN course_avail ca
            ON ca.code_module = c.code_module
           AND ca.code_presentation = c.code_presentation
        LEFT JOIN daily_bucketed db
            ON db.code_module = c.code_module
           AND db.code_presentation = c.code_presentation
           AND db.id_student = c.id_student
           AND db.resource_group = ca.resource_group
        LEFT JOIN totals t
            ON t.code_module = c.code_module
           AND t.code_presentation = c.code_presentation
           AND t.id_student = c.id_student
    """

    cohort_base = run_sql_query(config, q_base)
    q2_panel = run_sql_query(config, q_resource_panel)
    return {"cohort_base": cohort_base, "q2_panel": q2_panel}


def load_first_assessment_due_dates(
    spark: SparkSession,
    clean_assessments_dir: Path = Path("data/processed/clean/assessments"),
) -> pd.DataFrame:
    """Compute earliest non-Exam assessment due_date per course presentation from clean Parquet."""
    assessments_df = spark.read.parquet(str(clean_assessments_dir))
    w = Window.partitionBy("code_module", "code_presentation").orderBy(
        F.col("date").asc(), F.col("id_assessment").asc()
    )
    first_df = (
        assessments_df.filter((F.col("assessment_type") != "Exam") & F.col("date").isNotNull())
        .withColumn("rn", F.row_number().over(w))
        .filter(F.col("rn") == 1)
        .select(
            "code_module",
            "code_presentation",
            F.col("id_assessment").alias("first_assessment_id"),
            F.col("assessment_type").alias("first_assessment_type"),
            F.col("date").alias("first_due_date"),
        )
        .orderBy("first_due_date", "code_module", "code_presentation")
    )
    return first_df.toPandas()


def _spark_cohort_df(fsc: DataFrame, cutoff_day: int = CUTOFF_DAY) -> DataFrame:
    return fsc.filter(
        (F.col("date_unregistration").isNull() & (F.col("final_result") != "Withdrawn"))
        | (F.col("date_unregistration") > F.lit(cutoff_day))
    ).withColumn(
        "is_passed",
        F.when(F.col("final_result").isin("Pass", "Distinction"), F.lit(1)).otherwise(F.lit(0)),
    )


def verify_sql_vs_spark(
    spark: SparkSession,
    config: PostgresConfig,
    star_dir: Path = Path("data/processed/star"),
    sql_dir: Path = Path("sql"),
    cutoff_day: int = CUTOFF_DAY,
) -> dict[str, Any]:
    """Cross-validate PostgreSQL query outputs against independent PySpark computations."""
    fsc = spark.read.parquet(str(star_dir / "fact_student_course"))
    fda = spark.read.parquet(str(star_dir / "fact_daily_activity"))
    dat = spark.read.parquet(str(star_dir / "dim_activity_type"))

    # 1. Cohort counts
    sql_cohort = run_sql_file(config, sql_dir / "cohort_summary.sql")
    spark_cohort_tbl = (
        fsc.withColumn(
            "cohort_status",
            F.when(
                F.col("date_unregistration").isNotNull()
                & (F.col("date_unregistration") <= F.lit(cutoff_day)),
                F.lit("excluded_unregistered_le_60"),
            )
            .when(
                (F.col("final_result") == "Withdrawn") & F.col("date_unregistration").isNull(),
                F.lit("excluded_withdrawn_null_unreg"),
            )
            .otherwise(F.lit("included_enrolled_at_60")),
        )
        .groupBy("cohort_status")
        .agg(F.count("*").alias("n_registrations"))
        .toPandas()
    )
    merged_cohort = sql_cohort[["cohort_status", "n_registrations"]].merge(
        spark_cohort_tbl, on="cohort_status", suffixes=("_sql", "_spark")
    )
    cohort_match = bool(
        (merged_cohort["n_registrations_sql"] == merged_cohort["n_registrations_spark"]).all()
        and len(merged_cohort) == len(sql_cohort)
    )

    # 2. Q1 group counts & passed counts
    sql_q1 = run_sql_file(config, sql_dir / "q1_consistency_vs_volume.sql")
    cohort = _spark_cohort_df(fsc, cutoff_day=cutoff_day).select(
        "code_module", "code_presentation", "id_student", "final_result", "is_passed"
    )
    act_60 = (
        fda.filter(F.col("date") <= F.lit(cutoff_day))
        .groupBy("code_module", "code_presentation", "id_student")
        .agg(
            F.countDistinct("date").cast("int").alias("active_days_60"),
            F.sum("total_clicks").cast("int").alias("total_clicks_60"),
        )
    )
    q1_spark_base = (
        cohort.join(act_60, on=["code_module", "code_presentation", "id_student"], how="left")
        .fillna({"active_days_60": 0, "total_clicks_60": 0})
    )
    course_meds = q1_spark_base.groupBy("code_module", "code_presentation").agg(
        F.expr("percentile(active_days_60, 0.5)").alias("med_days"),
        F.expr("percentile(total_clicks_60, 0.5)").alias("med_clicks"),
    )
    q1_spark_summary = (
        q1_spark_base.join(course_meds, on=["code_module", "code_presentation"], how="inner")
        .withColumn(
            "behavior_group",
            F.when(
                (F.col("active_days_60") >= F.col("med_days"))
                & (F.col("total_clicks_60") >= F.col("med_clicks")),
                F.lit("High Frequency / High Volume"),
            )
            .when(
                (F.col("active_days_60") >= F.col("med_days"))
                & (F.col("total_clicks_60") < F.col("med_clicks")),
                F.lit("High Frequency / Low Volume"),
            )
            .when(
                (F.col("active_days_60") < F.col("med_days"))
                & (F.col("total_clicks_60") >= F.col("med_clicks")),
                F.lit("Low Frequency / High Volume"),
            )
            .otherwise(F.lit("Low Frequency / Low Volume")),
        )
        .groupBy("behavior_group")
        .agg(
            F.count("*").alias("n_registrations"),
            F.sum("is_passed").alias("passed_count"),
        )
        .toPandas()
    )
    m_q1 = sql_q1[["behavior_group", "n_registrations", "passed_count"]].merge(
        q1_spark_summary, on="behavior_group", suffixes=("_sql", "_spark")
    )
    q1_match = bool(
        (m_q1["n_registrations_sql"] == m_q1["n_registrations_spark"]).all()
        and (m_q1["passed_count_sql"] == m_q1["passed_count_spark"]).all()
        and len(m_q1) == 4
    )

    # 3. Q2 resource counts & median clicks
    sql_q2 = run_sql_file(config, sql_dir / "q2_resource_usage.sql")
    bucket_col = (
        F.when(F.col("activity_type").isin(*MAJOR_ACTIVITY_TYPES), F.col("activity_type"))
        .otherwise(F.lit("other"))
        .alias("resource_group")
    )
    daily_bucketed = (
        fda.filter(F.col("date") <= F.lit(cutoff_day))
        .join(F.broadcast(dat), on="activity_type_id", how="inner")
        .join(
            cohort.select("code_module", "code_presentation", "id_student"),
            on=["code_module", "code_presentation", "id_student"],
            how="inner",
        )
        .groupBy("code_module", "code_presentation", "id_student", bucket_col)
        .agg(F.sum("total_clicks").cast("int").alias("clicks_60"))
    )
    course_avail = (
        daily_bucketed.filter(F.col("clicks_60") > 0)
        .select("code_module", "code_presentation", "resource_group")
        .distinct()
    )
    q2_spark_summary = (
        cohort.withColumn(
            "outcome_group",
            F.when(F.col("is_passed") == 1, F.lit("Passed")).otherwise(F.lit("Not Passed")),
        )
        .join(course_avail, on=["code_module", "code_presentation"], how="inner")
        .join(
            daily_bucketed,
            on=["code_module", "code_presentation", "id_student", "resource_group"],
            how="left",
        )
        .fillna({"clicks_60": 0})
        .groupBy("resource_group", "outcome_group")
        .agg(
            F.count("*").alias("n_registrations"),
            F.round(F.expr("percentile(clicks_60, 0.5)"), 2).alias("median_clicks_60"),
        )
        .toPandas()
    )
    m_q2 = sql_q2[["resource_group", "outcome_group", "n_registrations", "median_clicks_60"]].merge(
        q2_spark_summary,
        on=["resource_group", "outcome_group"],
        suffixes=("_sql", "_spark"),
    )
    q2_match = bool(
        (m_q2["n_registrations_sql"] == m_q2["n_registrations_spark"]).all()
        and np.allclose(
            m_q2["median_clicks_60_sql"].astype(float),
            m_q2["median_clicks_60_spark"].astype(float),
            atol=0.01,
        )
        and len(m_q2) == len(sql_q2)
    )

    # 4. Q3 timeliness counts & pass counts
    sql_q3 = run_sql_file(config, sql_dir / "q3_assessment_behavior.sql")
    q3_spark_timeliness = (
        _spark_cohort_df(fsc, cutoff_day=cutoff_day)
        .withColumn(
            "group_label",
            F.when(F.col("first_assessment_banked"), F.lit("Banked (Transferred)"))
            .when(~F.col("first_assessment_submitted"), F.lit("Not Submitted"))
            .when(F.col("first_assessment_late") == F.lit(True), F.lit("Submitted Late"))
            .when(F.col("first_assessment_late") == F.lit(False), F.lit("Submitted On Time"))
            .otherwise(F.lit("Submitted (Lateness Unknown)")),
        )
        .groupBy("group_label")
        .agg(
            F.count("*").alias("n_registrations"),
            F.sum("is_passed").alias("passed_count"),
        )
        .toPandas()
    )
    sql_q3_t = sql_q3[sql_q3["section"] == "submission_timeliness"][
        ["group_label", "n_registrations", "passed_count"]
    ]
    m_q3 = sql_q3_t.merge(q3_spark_timeliness, on="group_label", suffixes=("_sql", "_spark"))
    q3_match = bool(
        (m_q3["n_registrations_sql"] == m_q3["n_registrations_spark"]).all()
        and (m_q3["passed_count_sql"] == m_q3["passed_count_spark"]).all()
        and len(m_q3) == len(sql_q3_t)
    )

    all_matched = cohort_match and q1_match and q2_match and q3_match
    if not all_matched:
        raise AssertionError(
            f"SQL vs Spark verification failed: cohort={cohort_match}, "
            f"q1={q1_match}, q2={q2_match}, q3={q3_match}"
        )

    return {
        "all_matched": all_matched,
        "cohort_match": cohort_match,
        "q1_match": q1_match,
        "q2_match": q2_match,
        "q3_match": q3_match,
        "sql_cohort": sql_cohort,
        "sql_q1": sql_q1,
        "sql_q2": sql_q2,
        "sql_q3": sql_q3,
    }
