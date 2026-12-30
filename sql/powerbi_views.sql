-- Power BI reporting views (Phase 3). Re-runnable: every view uses CREATE OR REPLACE.
-- All fact views carry course_key = code_module || '_' || code_presentation, which relates
-- many-to-one to v_pbi_dim_course.course_key.
-- v_pbi_resource_usage_60 is created separately from sql/q2_resource_usage.sql (src/powerbi_prep.py)
-- so its medians are exactly the Phase 2 SQL results.

-- Page filter dimension: 22 course presentations.
CREATE OR REPLACE VIEW v_pbi_dim_course AS
SELECT
    code_module || '_' || code_presentation AS course_key,
    code_module,
    code_presentation,
    LEFT(code_presentation, 4)::INTEGER AS presentation_year,
    RIGHT(code_presentation, 1) AS presentation_term,
    CASE RIGHT(code_presentation, 1) WHEN 'B' THEN 'February' ELSE 'October' END AS start_month,
    module_presentation_length
FROM dim_course;

-- Page 1 (Overview): every registration (32,593 rows). No personal attributes.
CREATE OR REPLACE VIEW v_pbi_student_course_overview AS
SELECT
    f.code_module || '_' || f.code_presentation AS course_key,
    f.code_module,
    f.code_presentation,
    f.id_student,
    f.final_result,
    CASE f.final_result
        WHEN 'Distinction' THEN 1 WHEN 'Pass' THEN 2 WHEN 'Fail' THEN 3 ELSE 4
    END AS final_result_order,
    CASE WHEN f.final_result IN ('Pass', 'Distinction') THEN 1 ELSE 0 END AS is_passed,
    CASE WHEN f.final_result IN ('Fail', 'Withdrawn') THEN 1 ELSE 0 END AS is_at_risk,
    CASE
        WHEN (f.date_unregistration IS NULL AND f.final_result <> 'Withdrawn')
          OR f.date_unregistration > 60 THEN 1 ELSE 0
    END AS in_cohort_60,
    CASE
        WHEN f.date_unregistration IS NOT NULL AND f.date_unregistration <= 28 THEN 0
        WHEN f.final_result = 'Withdrawn' AND f.date_unregistration IS NULL THEN 0
        WHEN f.date_registration IS NOT NULL AND f.date_registration > 28 THEN 0
        ELSE 1
    END AS in_cohort_28,
    f.num_of_prev_attempts,
    f.studied_credits,
    f.active_days,
    f.total_clicks
FROM fact_student_course f;

-- Pages 2 and 3 (Behavior & outcome, Profiles): the 60-day enrolled cohort (26,268 rows).
-- Combines Q1 behavior groups, Q3 first-assessment status and Q4 profiles in one row.
CREATE OR REPLACE VIEW v_pbi_cohort_60 AS
WITH course_medians AS (
    SELECT
        code_module,
        code_presentation,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY active_days_60) AS median_active_days_60,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY total_clicks_60) AS median_total_clicks_60
    FROM student_profiles
    GROUP BY code_module, code_presentation
)
SELECT
    p.code_module || '_' || p.code_presentation AS course_key,
    p.code_module,
    p.code_presentation,
    p.id_student,
    f.final_result,
    CASE WHEN f.final_result IN ('Pass', 'Distinction') THEN 1 ELSE 0 END AS is_passed,
    -- Q1
    CASE
        WHEN p.active_days_60 >= m.median_active_days_60
         AND p.total_clicks_60 >= m.median_total_clicks_60 THEN 'High Frequency / High Volume'
        WHEN p.active_days_60 >= m.median_active_days_60 THEN 'High Frequency / Low Volume'
        WHEN p.total_clicks_60 >= m.median_total_clicks_60 THEN 'Low Frequency / High Volume'
        ELSE 'Low Frequency / Low Volume'
    END AS behavior_group,
    CASE
        WHEN p.active_days_60 >= m.median_active_days_60
         AND p.total_clicks_60 >= m.median_total_clicks_60 THEN 1
        WHEN p.active_days_60 >= m.median_active_days_60 THEN 2
        WHEN p.total_clicks_60 >= m.median_total_clicks_60 THEN 3
        ELSE 4
    END AS behavior_group_order,
    -- Q3
    CASE
        WHEN f.first_assessment_banked THEN 'Banked (Transferred)'
        WHEN NOT f.first_assessment_submitted THEN 'Not Submitted'
        WHEN f.first_assessment_late IS TRUE THEN 'Submitted Late'
        WHEN f.first_assessment_late IS FALSE THEN 'Submitted On Time'
        ELSE 'Submitted (Lateness Unknown)'
    END AS first_assessment_status,
    CASE
        WHEN f.first_assessment_banked THEN 3
        WHEN NOT f.first_assessment_submitted THEN 4
        WHEN f.first_assessment_late IS FALSE THEN 1
        WHEN f.first_assessment_late IS TRUE THEN 2
        ELSE 5
    END AS first_assessment_status_order,
    f.first_assessment_score,
    CASE
        WHEN f.first_assessment_banked OR NOT f.first_assessment_submitted THEN NULL
        WHEN f.first_assessment_score IS NULL THEN 'Null Score'
        WHEN f.first_assessment_score < 40 THEN '0-39'
        WHEN f.first_assessment_score < 60 THEN '40-59'
        WHEN f.first_assessment_score < 80 THEN '60-79'
        ELSE '80-100'
    END AS first_score_band,
    (p.code_module, p.code_presentation) IN (('CCC', '2014B'), ('CCC', '2014J'), ('DDD', '2013B'))
        AS is_cma_artifact_course,
    (p.code_module = 'GGG') AS is_first_due_after_60,
    -- Q4
    p.cluster_id,
    p.profile_label,
    CASE WHEN p.cluster_id < 0 THEN 5 ELSE p.cluster_id + 1 END AS profile_order,
    p.is_active_60,
    p.active_days_60,
    p.total_clicks_60,
    p.clicks_per_active_day_60,
    p.share_oucontent_60,
    p.share_forumng_60,
    p.share_quiz_60
FROM student_profiles p
INNER JOIN fact_student_course f
    ON f.code_module = p.code_module
   AND f.code_presentation = p.code_presentation
   AND f.id_student = p.id_student
INNER JOIN course_medians m
    ON m.code_module = p.code_module
   AND m.code_presentation = p.code_presentation;

-- Page 4 (Early warning): 2014 test predictions of the selected model (15,630 rows).
CREATE OR REPLACE VIEW v_pbi_early_warning_predictions AS
SELECT
    code_module || '_' || code_presentation AS course_key,
    code_module,
    code_presentation,
    id_student,
    final_result,
    is_at_risk,
    risk_probability,
    predicted_at_risk,
    risk_level,
    CASE risk_level WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END AS risk_level_order,
    outcome_class,
    in_top20_of_presentation,
    is_unseen_module_2014,
    is_returning_student,
    active_days_28,
    submitted_assessments_28,
    missed_due_assessment_28,
    mean_score_28
FROM early_warning_predictions;

-- Page 4 (Early warning): 5 methods x 5 test slices (25 rows), precomputed on 2014 once.
DROP VIEW IF EXISTS v_pbi_early_warning_metrics;
CREATE VIEW v_pbi_early_warning_metrics AS
SELECT
    method,
    method_label,
    CASE method
        WHEN 'dummy' THEN 1
        WHEN 'single_rule' THEN 2
        WHEN 'logistic_regression' THEN 3
        WHEN 'gbt' THEN 4
        ELSE 5
    END AS method_order,
    is_selected_model,
    slice,
    CASE slice
        WHEN '2014 Total' THEN 1
        WHEN '2014B' THEN 2
        WHEN '2014J' THEN 3
        WHEN 'Seen 6 Modules' THEN 4
        ELSE 5
    END AS slice_order,
    n,
    n_at_risk,
    base_rate,
    threshold,
    tp, fp, fn, tn,
    alert_rate,
    precision_score,
    recall_score,
    f1_score,
    roc_auc,
    pr_auc,
    top20_n,
    top20_true_at_risk,
    top20_precision,
    top20_recall,
    ROUND((100 * recall_score)::NUMERIC, 1) AS caught_per_100_at_risk,
    ROUND((100 * precision_score)::NUMERIC, 1) AS true_per_100_alerts,
    ROUND((100 * top20_precision)::NUMERIC, 1) AS true_per_100_top20
FROM early_warning_metrics
WHERE is_main_slice;
