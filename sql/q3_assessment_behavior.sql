-- Question 3: First Assessment Behavior (Score and Late Submission) vs. Course Outcome
-- Evaluated on the 60-day enrolled cohort.
-- Students whose first scheduled assessment was transferred from a prior presentation
-- (is_banked = 1 -> first_assessment_banked = TRUE) are separated from true non-submitters.

WITH cohort_60 AS (
    SELECT
        code_module,
        code_presentation,
        id_student,
        final_result,
        CASE WHEN final_result IN ('Pass', 'Distinction') THEN 1 ELSE 0 END AS is_passed,
        first_assessment_submitted,
        first_assessment_banked,
        first_assessment_score,
        first_assessment_late,
        first_assessment_days_late
    FROM fact_student_course
    WHERE (date_unregistration IS NULL AND final_result <> 'Withdrawn')
       OR date_unregistration > 60
),
timeliness_summary AS (
    SELECT
        'submission_timeliness' AS section,
        CASE
            WHEN first_assessment_banked THEN 'Banked (Transferred)'
            WHEN NOT first_assessment_submitted THEN 'Not Submitted'
            WHEN first_assessment_late IS TRUE THEN 'Submitted Late'
            WHEN first_assessment_late IS FALSE THEN 'Submitted On Time'
            ELSE 'Submitted (Lateness Unknown)'
        END AS group_label,
        CASE
            WHEN first_assessment_banked THEN 3
            WHEN NOT first_assessment_submitted THEN 4
            WHEN first_assessment_late IS FALSE THEN 1
            WHEN first_assessment_late IS TRUE THEN 2
            ELSE 5
        END AS sort_order,
        COUNT(*) AS n_registrations,
        COUNT(DISTINCT id_student) AS unique_students,
        SUM(is_passed) AS passed_count,
        ROUND(100.0 * SUM(is_passed) / COUNT(*), 2) AS pass_rate_pct,
        ROUND((PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY first_assessment_score))::NUMERIC, 2) AS median_score,
        ROUND((PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY first_assessment_days_late))::NUMERIC, 2) AS median_days_late
    FROM cohort_60
    GROUP BY 1, 2, 3
),
score_band_summary AS (
    SELECT
        'first_assessment_score_band' AS section,
        CASE
            WHEN first_assessment_banked THEN 'Banked (Transferred)'
            WHEN NOT first_assessment_submitted THEN 'Not Submitted'
            WHEN first_assessment_score IS NULL THEN 'Submitted (Null Score)'
            WHEN first_assessment_score < 40 THEN '0-39'
            WHEN first_assessment_score < 60 THEN '40-59'
            WHEN first_assessment_score < 80 THEN '60-79'
            ELSE '80-100'
        END AS group_label,
        CASE
            WHEN first_assessment_banked THEN 6
            WHEN NOT first_assessment_submitted THEN 7
            WHEN first_assessment_score IS NULL THEN 5
            WHEN first_assessment_score < 40 THEN 1
            WHEN first_assessment_score < 60 THEN 2
            WHEN first_assessment_score < 80 THEN 3
            ELSE 4
        END AS sort_order,
        COUNT(*) AS n_registrations,
        COUNT(DISTINCT id_student) AS unique_students,
        SUM(is_passed) AS passed_count,
        ROUND(100.0 * SUM(is_passed) / COUNT(*), 2) AS pass_rate_pct,
        ROUND((PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY first_assessment_score))::NUMERIC, 2) AS median_score,
        ROUND((PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY first_assessment_days_late))::NUMERIC, 2) AS median_days_late
    FROM cohort_60
    GROUP BY 1, 2, 3
),
combined AS (
    SELECT * FROM timeliness_summary
    UNION ALL
    SELECT * FROM score_band_summary
)
SELECT
    section,
    group_label,
    n_registrations,
    ROUND(100.0 * n_registrations / SUM(n_registrations) OVER (PARTITION BY section), 2) AS pct_of_cohort,
    unique_students,
    passed_count,
    pass_rate_pct,
    median_score,
    median_days_late
FROM combined
ORDER BY section, sort_order;
