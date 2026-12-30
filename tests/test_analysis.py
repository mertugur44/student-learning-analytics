"""Unit tests for Phase 2 cohort rules, statistical tests, and sensitivity helpers."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.analysis import (
    assign_cohort_60,
    classify_q1_groups,
    compute_cmh_test,
    compute_mann_whitney_rank_biserial,
    compute_q1_analysis,
    compute_q2_analysis,
    compute_q3_analysis,
    compute_two_by_two_stats,
    holm_bonferroni_adjust,
    select_earliest_student_registration,
)


def test_assign_cohort_60_excludes_early_withdrawals_and_null_unreg_withdrawn() -> None:
    df = pd.DataFrame(
        [
            {"id_student": 1, "date_unregistration": np.nan, "final_result": "Pass"},
            {"id_student": 2, "date_unregistration": 61.0, "final_result": "Withdrawn"},
            {"id_student": 3, "date_unregistration": 60.0, "final_result": "Withdrawn"},
            {"id_student": 4, "date_unregistration": 15.0, "final_result": "Fail"},
            {"id_student": 5, "date_unregistration": np.nan, "final_result": "Withdrawn"},
            {"id_student": 6, "date_unregistration": np.nan, "final_result": "Distinction"},
        ]
    )
    out = assign_cohort_60(df, cutoff_day=60)
    statuses = dict(zip(out["id_student"], out["cohort_status"], strict=True))
    assert statuses == {
        1: "included_enrolled_at_60",
        2: "included_enrolled_at_60",
        3: "excluded_unregistered_le_60",
        4: "excluded_unregistered_le_60",
        5: "excluded_withdrawn_null_unreg",
        6: "included_enrolled_at_60",
    }
    assert out.loc[out["id_student"] == 1, "is_passed"].iloc[0] == 1
    assert out.loc[out["id_student"] == 6, "is_passed"].iloc[0] == 1
    assert out.loc[out["id_student"] == 2, "is_passed"].iloc[0] == 0


def test_select_earliest_student_registration_is_deterministic() -> None:
    df = pd.DataFrame(
        [
            {"id_student": 10, "code_presentation": "2014J", "code_module": "AAA"},
            {"id_student": 10, "code_presentation": "2013J", "code_module": "BBB"},
            {"id_student": 10, "code_presentation": "2013J", "code_module": "AAA"},
            {"id_student": 20, "code_presentation": "2014B", "code_module": "CCC"},
        ]
    )
    single = select_earliest_student_registration(df)
    assert len(single) == 2
    row10 = single[single["id_student"] == 10].iloc[0]
    assert row10["code_presentation"] == "2013J"
    assert row10["code_module"] == "AAA"


def test_classify_q1_groups_uses_within_course_medians() -> None:
    # Course AAA has low scale (median days=5, median clicks=50).
    # Course BBB has high scale (median days=25, median clicks=500).
    df = pd.DataFrame(
        [
            # AAA: days [2, 4, 6, 8] -> med=5; clicks [20, 80, 40, 100] -> med=60
            ("AAA", "2013J", 1, 2, 20),
            ("AAA", "2013J", 2, 4, 80),
            ("AAA", "2013J", 3, 6, 40),
            ("AAA", "2013J", 4, 8, 100),
            # BBB: days [10, 20, 30, 40] -> med=25; clicks [100, 600, 400, 900] -> med=500
            ("BBB", "2013J", 5, 10, 100),
            ("BBB", "2013J", 6, 20, 600),
            ("BBB", "2013J", 7, 30, 400),
            ("BBB", "2013J", 8, 40, 900),
        ],
        columns=[
            "code_module",
            "code_presentation",
            "id_student",
            "active_days_60",
            "total_clicks_60",
        ],
    )
    grouped = classify_q1_groups(df)
    by_id = dict(zip(grouped["id_student"], grouped["behavior_group"], strict=True))
    assert by_id[1] == "Low Frequency / Low Volume"
    assert by_id[2] == "Low Frequency / High Volume"
    assert by_id[3] == "High Frequency / Low Volume"
    assert by_id[4] == "High Frequency / High Volume"
    assert by_id[5] == "Low Frequency / Low Volume"
    assert by_id[6] == "Low Frequency / High Volume"
    assert by_id[7] == "High Frequency / Low Volume"
    assert by_id[8] == "High Frequency / High Volume"


def test_two_by_two_stats_and_cmh_hand_calculated() -> None:
    res = compute_two_by_two_stats(a_pass=30, a_fail=10, b_pass=10, b_fail=30)
    assert res["test_name"] == "Pearson chi-square"
    assert res["pass_rate_a_pct"] == 75.0
    assert res["pass_rate_b_pct"] == 25.0
    assert res["diff_pp"] == 50.0
    assert res["odds_ratio"] == pytest.approx(9.0, rel=1e-6)
    assert res["cramers_v"] == pytest.approx(0.5, rel=1e-6)
    assert res["p_value"] < 0.001

    # Small counts trigger Fisher exact
    small = compute_two_by_two_stats(a_pass=4, a_fail=1, b_pass=1, b_fail=4)
    assert small["test_name"] == "Fisher exact"

    # CMH across two balanced strata with constant OR = 4.0
    rows = []
    for mod in ("AAA", "BBB"):
        for grp, passed, cnt in (("A", 1, 20), ("A", 0, 10), ("B", 1, 10), ("B", 0, 20)):
            row = {
                "code_module": mod,
                "code_presentation": "2013J",
                "grp": grp,
                "is_passed": passed,
            }
            rows.extend([row] * cnt)
    cmh = compute_cmh_test(pd.DataFrame(rows), "grp", "A", "B")
    assert cmh["strata_used"] == 2
    assert cmh["common_or"] == pytest.approx(4.0, rel=1e-6)
    assert cmh["strata_pos_higher"] == 2
    assert cmh["p_value"] < 0.001


def test_mann_whitney_rank_biserial_and_holm_bonferroni() -> None:
    # Strictly separated groups -> r_rb = +1.0 when pos > neg, -1.0 when pos < neg
    res_pos = compute_mann_whitney_rank_biserial([10, 12, 14], [1, 2, 3])
    assert res_pos["rank_biserial"] == pytest.approx(1.0, abs=1e-12)
    res_neg = compute_mann_whitney_rank_biserial([1, 2, 3], [10, 12, 14])
    assert res_neg["rank_biserial"] == pytest.approx(-1.0, abs=1e-12)
    res_eq = compute_mann_whitney_rank_biserial([1, 2, 3], [1, 2, 3])
    assert res_eq["rank_biserial"] == pytest.approx(0.0, abs=1e-12)

    adj = holm_bonferroni_adjust([0.001, 0.04, 0.03, 0.20])
    # Sorted: 0.001 (*4=0.004), 0.03 (*3=0.09), 0.04 (*2=0.08 -> monotonicity 0.09), 0.20 (*1=0.20)
    assert adj == pytest.approx([0.004, 0.09, 0.09, 0.20], abs=1e-12)


def test_q1_q2_q3_end_to_end_on_synthetic_data() -> None:
    rng = np.random.default_rng(7)
    n = 40
    base = pd.DataFrame(
        {
            "code_module": ["AAA"] * 20 + ["GGG"] * 20,
            "code_presentation": ["2013J"] * 40,
            "id_student": list(range(1, 36)) + [1, 2, 3, 4, 5],
            "active_days_60": rng.integers(1, 40, size=n),
            "total_clicks_60": rng.integers(10, 400, size=n),
            "final_result": (
                ["Pass"] * 12 + ["Fail"] * 8 + ["Distinction"] * 10 + ["Withdrawn"] * 10
            ),
            "first_assessment_submitted": [True] * 34 + [False] * 6,
            "first_assessment_banked": [False] * 34 + [True] * 2 + [False] * 4,
            "first_assessment_score": (
                [85.0] * 12 + [45.0] * 8 + [90.0] * 10 + [40.0] * 4 + [np.nan] * 6
            ),
            "first_assessment_late": (
                [False] * 14 + [True] * 6 + [False] * 10 + [True] * 4 + [None] * 6
            ),
        }
    )
    base["is_passed"] = base["final_result"].isin(["Pass", "Distinction"]).astype(int)

    q1 = compute_q1_analysis(base)
    assert int(q1["summary_all"]["n_registrations"].sum()) == 40
    assert int(q1["summary_single"]["n_registrations"].sum()) == 35

    panel = pd.DataFrame(
        {
            "code_module": base["code_module"],
            "code_presentation": base["code_presentation"],
            "id_student": base["id_student"],
            "final_result": base["final_result"],
            "is_passed": base["is_passed"],
            "resource_group": ["oucontent"] * n,
            "clicks_60": np.where(base["is_passed"] == 1, 100, 20),
            "share_60": np.where(base["is_passed"] == 1, 0.5, 0.2),
        }
    )
    q2 = compute_q2_analysis(panel)
    assert q2["results_all"].iloc[0]["clicks_rank_biserial"] == pytest.approx(1.0, abs=1e-6)
    assert not math.isnan(q2["results_single"].iloc[0]["clicks_p_holm"])

    due_dates = pd.DataFrame(
        [
            {"code_module": "AAA", "code_presentation": "2013J", "first_due_date": 19},
            {"code_module": "GGG", "code_presentation": "2013J", "first_due_date": 61},
        ]
    )
    q3 = compute_q3_analysis(base, first_due_dates_df=due_dates, cutoff_day=60)
    assert q3["due_after_cutoff_affected_rows"] == 20
    assert q3["excluding_due_after_60"]["n_total"] == 20
    assert q3["single_student"]["n_total"] == 35
    assert q3["all"]["score_mw"]["rank_biserial"] > 0.5
    assert q3["all"]["n_banked"] == 2
    assert q3["all"]["n_not_submitted"] == 4


def test_q3_separates_banked_first_assessment_from_non_submitters() -> None:
    """Banked first assessments must be counted separately and excluded from Not Submitted."""
    df = pd.DataFrame(
        [
            # 4 submitted (2 Pass, 2 Fail; 2 on-time Pass, 2 late Fail)
            ("AAA", "2013J", 1, "Pass", 1, True, False, 85.0, False),
            ("AAA", "2013J", 2, "Pass", 1, True, False, 80.0, False),
            ("AAA", "2013J", 3, "Fail", 0, True, False, 45.0, True),
            ("AAA", "2013J", 4, "Fail", 0, True, False, 40.0, True),
            # 2 banked first assessment (1 Pass, 1 Fail -> 50.0% pass rate)
            ("AAA", "2013J", 5, "Pass", 1, False, True, np.nan, None),
            ("AAA", "2013J", 6, "Fail", 0, False, True, np.nan, None),
            # 4 true non-submitters (0 Pass, 4 Fail -> 0.0% pass rate)
            ("AAA", "2013J", 7, "Fail", 0, False, False, np.nan, None),
            ("AAA", "2013J", 8, "Fail", 0, False, False, np.nan, None),
            ("AAA", "2013J", 9, "Withdrawn", 0, False, False, np.nan, None),
            ("AAA", "2013J", 10, "Fail", 0, False, False, np.nan, None),
        ],
        columns=[
            "code_module",
            "code_presentation",
            "id_student",
            "final_result",
            "is_passed",
            "first_assessment_submitted",
            "first_assessment_banked",
            "first_assessment_score",
            "first_assessment_late",
        ],
    )
    due_dates = pd.DataFrame(
        [{"code_module": "AAA", "code_presentation": "2013J", "first_due_date": 19}]
    )
    res = compute_q3_analysis(df, first_due_dates_df=due_dates, cutoff_day=60)["all"]
    assert res["n_submitted"] == 4
    assert res["n_banked"] == 2
    assert res["banked_pass_rate_pct"] == 50.0
    assert res["n_not_submitted"] == 4
    assert res["not_submitted_pass_rate_pct"] == 0.0
    assert res["n_submitted"] + res["n_banked"] + res["n_not_submitted"] == 10
