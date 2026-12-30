-- Phase 2 Cohort Definition and Exclusion Audit (T = 60 days)
-- Includes student-course registrations still enrolled at day 60:
--   (date_unregistration IS NULL AND final_result <> 'Withdrawn') OR date_unregistration > 60
-- Explicitly audits exclusions so early withdrawals do not distort behavioral comparisons.

WITH classified AS (
    SELECT
        code_module,
        code_presentation,
        id_student,
        final_result,
        date_unregistration,
        CASE
            WHEN date_unregistration IS NOT NULL AND date_unregistration <= 60
                THEN 'excluded_unregistered_le_60'
            WHEN final_result = 'Withdrawn' AND date_unregistration IS NULL
                THEN 'excluded_withdrawn_null_unreg'
            ELSE 'included_enrolled_at_60'
        END AS cohort_status
    FROM fact_student_course
)
SELECT
    cohort_status,
    COUNT(*) AS n_registrations,
    ROUND(
        100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
        2
    ) AS pct_of_total,
    COUNT(DISTINCT id_student) AS unique_students,
    SUM(CASE WHEN final_result IN ('Pass', 'Distinction') THEN 1 ELSE 0 END) AS passed_count,
    ROUND(
        100.0 * SUM(CASE WHEN final_result IN ('Pass', 'Distinction') THEN 1 ELSE 0 END)
        / NULLIF(COUNT(*), 0),
        2
    ) AS pass_rate_pct
FROM classified
GROUP BY cohort_status
ORDER BY
    CASE cohort_status
        WHEN 'included_enrolled_at_60' THEN 1
        WHEN 'excluded_unregistered_le_60' THEN 2
        ELSE 3
    END;
