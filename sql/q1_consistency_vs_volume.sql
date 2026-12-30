-- Question 1: Consistency (frequency) vs. Volume (clicks) in the first 60 days
-- Thresholds (median active_days_60 and median total_clicks_60) are computed separately
-- within each (code_module, code_presentation) on the 60-day enrolled cohort.

WITH cohort_60 AS (
    SELECT
        code_module,
        code_presentation,
        id_student,
        final_result,
        CASE WHEN final_result IN ('Pass', 'Distinction') THEN 1 ELSE 0 END AS is_passed
    FROM fact_student_course
    WHERE (date_unregistration IS NULL AND final_result <> 'Withdrawn')
       OR date_unregistration > 60
),
activity_60 AS (
    SELECT
        c.code_module,
        c.code_presentation,
        c.id_student,
        c.final_result,
        c.is_passed,
        COUNT(DISTINCT d.date)::INTEGER AS active_days_60,
        COALESCE(SUM(d.total_clicks), 0)::INTEGER AS total_clicks_60
    FROM cohort_60 c
    LEFT JOIN fact_daily_activity d
        ON d.code_module = c.code_module
       AND d.code_presentation = c.code_presentation
       AND d.id_student = c.id_student
       AND d.date <= 60
    GROUP BY
        c.code_module,
        c.code_presentation,
        c.id_student,
        c.final_result,
        c.is_passed
),
course_medians AS (
    SELECT
        code_module,
        code_presentation,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY active_days_60) AS median_active_days_60,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY total_clicks_60) AS median_total_clicks_60
    FROM activity_60
    GROUP BY code_module, code_presentation
),
grouped AS (
    SELECT
        a.*,
        CASE
            WHEN a.active_days_60 >= m.median_active_days_60
             AND a.total_clicks_60 >= m.median_total_clicks_60
                THEN 'High Frequency / High Volume'
            WHEN a.active_days_60 >= m.median_active_days_60
             AND a.total_clicks_60 < m.median_total_clicks_60
                THEN 'High Frequency / Low Volume'
            WHEN a.active_days_60 < m.median_active_days_60
             AND a.total_clicks_60 >= m.median_total_clicks_60
                THEN 'Low Frequency / High Volume'
            ELSE 'Low Frequency / Low Volume'
        END AS behavior_group
    FROM activity_60 a
    INNER JOIN course_medians m
        ON m.code_module = a.code_module
       AND m.code_presentation = a.code_presentation
)
SELECT
    behavior_group,
    COUNT(*) AS n_registrations,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_cohort,
    COUNT(DISTINCT id_student) AS unique_students,
    SUM(is_passed) AS passed_count,
    ROUND(100.0 * SUM(is_passed) / COUNT(*), 2) AS pass_rate_pct,
    ROUND(100.0 * SUM(CASE WHEN final_result = 'Distinction' THEN 1 ELSE 0 END) / COUNT(*), 2) AS distinction_pct,
    ROUND(100.0 * SUM(CASE WHEN final_result = 'Pass' THEN 1 ELSE 0 END) / COUNT(*), 2) AS pass_only_pct,
    ROUND(100.0 * SUM(CASE WHEN final_result = 'Fail' THEN 1 ELSE 0 END) / COUNT(*), 2) AS fail_pct,
    ROUND(100.0 * SUM(CASE WHEN final_result = 'Withdrawn' THEN 1 ELSE 0 END) / COUNT(*), 2) AS withdrawn_after_60_pct,
    ROUND((PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY active_days_60))::NUMERIC, 2) AS median_active_days_60,
    ROUND((PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY total_clicks_60))::NUMERIC, 2) AS median_total_clicks_60
FROM grouped
GROUP BY behavior_group
ORDER BY
    CASE behavior_group
        WHEN 'High Frequency / High Volume' THEN 1
        WHEN 'High Frequency / Low Volume' THEN 2
        WHEN 'Low Frequency / High Volume' THEN 3
        ELSE 4
    END;
