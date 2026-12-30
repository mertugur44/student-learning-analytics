# Data Quality Report

Full output of the 40 automated data quality checks executed by `src/quality.py` on the raw Open University Learning Analytics Dataset (OULAD) and stored in PostgreSQL (`data_quality_report`). No raw rows are dropped silently during ingestion.

## Summary

- **Total checks executed:** 40 (across all 7 OULAD CSV tables, 10,900,970 raw rows)
- **Referential integrity orphans found:** 0 across all 7 foreign-key relationships
- **Out-of-range numeric values found:** 0 (`score` outside `[0, 100]`, `weight` outside `[0, 100]`, or `sum_click <= 0`)
- **Primary key duplicates found:** 0 across `courses`, `assessments`, `vle`, `student_info`, `student_registration`, and `student_assessment`

## All 40 Quality Checks

| # | Table | Issue / Check | Category | Affected Rows | Action Taken | Why |
|---:|---|---|---|---:|---|---|
| 1 | `student_info` | `student_attribute_variance_age_band` | Attribute stability | 72 / 28,785 (0.25%) | Placed in `fact_student_course` | 72 unique students change `age_band` across presentations, so it is registration-level rather than student-invariant. |
| 2 | `student_info` | `student_attribute_variance_disability` | Attribute stability | 0 / 28,785 (0.00%) | Placed in `dim_student` | Invariant across all course registrations for every unique student. |
| 3 | `student_info` | `student_attribute_variance_gender` | Attribute stability | 0 / 28,785 (0.00%) | Placed in `dim_student` | Invariant across all course registrations for every unique student. |
| 4 | `student_info` | `student_attribute_variance_highest_education` | Attribute stability | 0 / 28,785 (0.00%) | Placed in `dim_student` | Invariant across all course registrations for every unique student. |
| 5 | `student_info` | `student_attribute_variance_imd_band` | Attribute stability | 0 / 28,785 (0.00%) | Placed in `dim_student` | Invariant across all course registrations (including consistent NULLs) for every unique student. |
| 6 | `student_info` | `student_attribute_variance_num_of_prev_attempts` | Attribute stability | 1,403 / 28,785 (4.87%) | Placed in `fact_student_course` | 1,403 unique students have different prior-attempt counts across courses/presentations. |
| 7 | `student_info` | `student_attribute_variance_region` | Attribute stability | 0 / 28,785 (0.00%) | Placed in `dim_student` | Invariant across all course registrations for every unique student. |
| 8 | `student_info` | `student_attribute_variance_studied_credits` | Attribute stability | 1,149 / 28,785 (3.99%) | Placed in `fact_student_course` | 1,149 unique students take different total credit loads across presentations. |
| 9 | `student_assessment` | `post_course_submission_dates` | Date anomaly | 85 / 173,912 (0.05%) | Kept; flagged in report | `date_submitted > module_presentation_length` can reflect delayed or extended assessment handling; retained without silent deletion. |
| 10 | `student_assessment` | `pre_course_submission_dates` | Date anomaly | 2,057 / 173,912 (1.18%) | Kept; flagged in report | Negative `date_submitted` values occur for early or banked submissions (`date` is relative to course start day 0). |
| 11 | `student_registration` | `unregistration_before_registration` | Date anomaly | 0 / 32,593 (0.00%) | No action needed | No registration has `date_unregistration < date_registration`. |
| 12 | `student_vle` | `post_course_vle_dates` | Date anomaly | 0 / 10,655,280 (0.00%) | No action needed | No VLE interaction occurs after `module_presentation_length`. |
| 13 | `student_vle` | `pre_course_vle_dates` | Date anomaly | 688,988 / 10,655,280 (6.47%) | Kept as valid activity | Negative `date` values represent legitimate pre-course VLE access before official course start (day 0). |
| 14 | `student_assessment` | `banked_assessments` | Domain rule | 1,909 / 173,912 (1.10%) | Kept in clean table; excluded from first-assessment & late metrics; counted in `banked_assessments_count` | `is_banked = 1` scores are transferred from prior presentations and would distort current-term first-assessment score and lateness metrics. |
| 15 | `student_registration` | `non_withdrawn_has_unregistration_date` | Domain rule | 9 / 32,593 (0.03%) | Kept as-is; flagged in report | Minor source inconsistency where `final_result != 'Withdrawn'` still carries a non-null `date_unregistration`; preserved for transparency. |
| 16 | `student_registration` | `withdrawn_missing_unregistration_date` | Domain rule | 93 / 32,593 (0.29%) | Kept as-is; flagged in report | Source records marked `final_result = 'Withdrawn'` lack a recorded `date_unregistration`; preserved without imputing an unregistration day. |
| 17 | `assessments` | `duplicate_primary_key` | Duplicates | 0 / 206 (0.00%) | All rows kept | Key `id_assessment` is unique. |
| 18 | `courses` | `duplicate_primary_key` | Duplicates | 0 / 22 (0.00%) | All rows kept | Key `(code_module, code_presentation)` is unique. |
| 19 | `student_assessment` | `duplicate_primary_key` | Duplicates | 0 / 173,912 (0.00%) | All rows kept | Key `(id_assessment, id_student)` is unique. |
| 20 | `student_info` | `duplicate_primary_key` | Duplicates | 0 / 32,593 (0.00%) | All rows kept | Key `(code_module, code_presentation, id_student)` is unique. |
| 21 | `student_registration` | `duplicate_primary_key` | Duplicates | 0 / 32,593 (0.00%) | All rows kept | Key `(code_module, code_presentation, id_student)` is unique. |
| 22 | `student_vle` | `exact_duplicate_rows` | Duplicates | 787,170 / 10,655,280 (7.39%) | Kept by default (not deduplicated) | 642,613 groups (1,429,783 involved rows; 787,170 excess rows) account for 1,262,036 / 39,605,099 total clicks (3.19% impact). Because `studentVle` records multiple entries per student-site-day even with differing click counts, exact duplicates cannot be conclusively separated from distinct same-day sessions with equal clicks. |
| 23 | `vle` | `duplicate_primary_key` | Duplicates | 0 / 6,364 (0.00%) | All rows kept | Key `id_site` is unique. |
| 24 | `assessments` | `invalid_weight_range` | Invalid values | 0 / 206 (0.00%) | No action needed | All non-null assessment weights fall within `[0, 100]`. |
| 25 | `student_assessment` | `invalid_score_range` | Invalid values | 0 / 173,912 (0.00%) | No action needed | All non-null assessment scores fall within `[0, 100]`. |
| 26 | `student_vle` | `non_positive_sum_click` | Invalid values | 0 / 10,655,280 (0.00%) | No action needed | Every VLE interaction row has `sum_click > 0`. |
| 27 | `assessments` | `null_date` | Null values | 11 / 206 (5.34%) | Kept as `NULL`; excluded from due-date/late calculations | All 11 rows are `Exam` assessments whose due dates are missing (`?`) in OULAD. |
| 28 | `student_assessment` | `null_score` | Null values | 173 / 173,912 (0.10%) | Kept as `NULL` (never imputed to `0`) | Raw `?` scores represent missing/ungraded results, not a scored zero. |
| 29 | `student_info` | `null_imd_band` | Null values | 1,111 / 32,593 (3.41%) | Kept as `NULL` in `dim_student` | Missing socio-economic IMD band (`?`) is preserved without imputation. |
| 30 | `student_registration` | `null_date_registration` | Null values | 45 / 32,593 (0.14%) | Kept as `NULL` in `fact_student_course` | Raw `?` registration dates are preserved without artificial imputation. |
| 31 | `student_registration` | `null_date_unregistration` | Null values | 22,521 / 32,593 (69.10%) | Kept as `NULL` | Expected for students who remained enrolled and did not unregister. |
| 32 | `vle` | `null_week_from` | Null values | 5,243 / 6,364 (82.39%) | Kept as `NULL` in clean `vle` Parquet | Most VLE resources are not restricted to a specific start week in OULAD (`?`). |
| 33 | `vle` | `null_week_to` | Null values | 5,243 / 6,364 (82.39%) | Kept as `NULL` in clean `vle` Parquet | Most VLE resources are not restricted to a specific end week in OULAD (`?`). |
| 34 | `student_assessment` | `orphan_vs_assessments` | Referential integrity | 0 / 173,912 (0.00%) | No action needed | Every submission matches an `id_assessment` in `assessments`. |
| 35 | `student_assessment` | `orphan_vs_student_info` | Referential integrity | 0 / 173,912 (0.00%) | No action needed | Every submission maps to a valid `(code_module, code_presentation, id_student)` in `student_info`. |
| 36 | `student_info` | `orphan_vs_courses` | Referential integrity | 0 / 32,593 (0.00%) | No action needed | Every registration maps to a valid `(code_module, code_presentation)` in `courses`. |
| 37 | `student_info` | `orphan_vs_student_registration` | Referential integrity | 0 / 32,593 (0.00%) | No action needed | Every `student_info` row has a matching `student_registration` row. |
| 38 | `student_registration` | `orphan_vs_student_info` | Referential integrity | 0 / 32,593 (0.00%) | No action needed | Every `student_registration` row has a matching `student_info` row. |
| 39 | `student_vle` | `orphan_vs_student_info` | Referential integrity | 0 / 10,655,280 (0.00%) | No action needed | Every VLE interaction maps to a valid registration in `student_info`, enabling strict FK enforcement on `fact_daily_activity`. |
| 40 | `student_vle` | `orphan_vs_vle` | Referential integrity | 0 / 10,655,280 (0.00%) | No action needed | Every VLE interaction matches `(id_site, code_module, code_presentation)` in `vle`. |
