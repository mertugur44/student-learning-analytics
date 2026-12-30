-- Question 2: Resource Usage by Outcome in the first 60 days
-- Compares Passed (Pass + Distinction) vs. Not Passed (Fail + Withdrawn after day 60)
-- across 9 resource buckets (8 major types + other), evaluated per resource only on
-- course presentations where that resource was active during days <= 60.

WITH cohort_60 AS (
    SELECT
        code_module,
        code_presentation,
        id_student,
        final_result,
        CASE
            WHEN final_result IN ('Pass', 'Distinction') THEN 'Passed'
            ELSE 'Not Passed'
        END AS outcome_group
    FROM fact_student_course
    WHERE (date_unregistration IS NULL AND final_result <> 'Withdrawn')
       OR date_unregistration > 60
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
    INNER JOIN dim_activity_type a
        ON a.activity_type_id = d.activity_type_id
    INNER JOIN cohort_60 c
        ON c.code_module = d.code_module
       AND c.code_presentation = d.code_presentation
       AND c.id_student = d.id_student
    WHERE d.date <= 60
    GROUP BY
        d.code_module,
        d.code_presentation,
        d.id_student,
        CASE
            WHEN a.activity_type IN (
                'oucontent', 'forumng', 'quiz', 'homepage',
                'subpage', 'resource', 'ouwiki', 'url'
            ) THEN a.activity_type
            ELSE 'other'
        END
),
course_resource_availability AS (
    SELECT DISTINCT
        code_module,
        code_presentation,
        resource_group
    FROM daily_bucketed
    WHERE clicks_60 > 0
),
student_totals AS (
    SELECT
        code_module,
        code_presentation,
        id_student,
        SUM(clicks_60)::INTEGER AS total_clicks_60
    FROM daily_bucketed
    GROUP BY code_module, code_presentation, id_student
),
student_resource_panel AS (
    SELECT
        c.code_module,
        c.code_presentation,
        c.id_student,
        c.outcome_group,
        cra.resource_group,
        COALESCE(db.clicks_60, 0) AS clicks_60,
        COALESCE(st.total_clicks_60, 0) AS total_clicks_60,
        CASE
            WHEN COALESCE(st.total_clicks_60, 0) > 0
                THEN COALESCE(db.clicks_60, 0)::DOUBLE PRECISION / st.total_clicks_60
            ELSE NULL
        END AS share_60
    FROM cohort_60 c
    INNER JOIN course_resource_availability cra
        ON cra.code_module = c.code_module
       AND cra.code_presentation = c.code_presentation
    LEFT JOIN daily_bucketed db
        ON db.code_module = c.code_module
       AND db.code_presentation = c.code_presentation
       AND db.id_student = c.id_student
       AND db.resource_group = cra.resource_group
    LEFT JOIN student_totals st
        ON st.code_module = c.code_module
       AND st.code_presentation = c.code_presentation
       AND st.id_student = c.id_student
),
resource_summary AS (
    SELECT
        resource_group,
        outcome_group,
        COUNT(DISTINCT (code_module, code_presentation)) AS n_courses_with_resource,
        COUNT(*) AS n_registrations,
        COUNT(share_60) AS n_active_for_share,
        ROUND(100.0 * SUM(CASE WHEN clicks_60 > 0 THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_using_resource,
        ROUND(AVG(clicks_60)::NUMERIC, 2) AS mean_clicks_60,
        ROUND((PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY clicks_60))::NUMERIC, 2) AS median_clicks_60,
        ROUND(
            (
                PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY clicks_60)
                - PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY clicks_60)
            )::NUMERIC,
            2
        ) AS iqr_clicks_60,
        ROUND((100.0 * AVG(share_60))::NUMERIC, 2) AS mean_share_pct,
        ROUND((100.0 * PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY share_60))::NUMERIC, 2) AS median_share_pct
    FROM student_resource_panel
    GROUP BY resource_group, outcome_group
)
SELECT
    resource_group,
    outcome_group,
    n_courses_with_resource,
    n_registrations,
    n_active_for_share,
    pct_using_resource,
    mean_clicks_60,
    median_clicks_60,
    iqr_clicks_60,
    mean_share_pct,
    median_share_pct,
    RANK() OVER (PARTITION BY outcome_group ORDER BY median_clicks_60 DESC, mean_clicks_60 DESC) AS click_rank_in_outcome
FROM resource_summary
ORDER BY resource_group, outcome_group DESC;
