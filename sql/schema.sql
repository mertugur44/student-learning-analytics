-- Star schema for Open University Learning Analytics Dataset (OULAD)
-- Dimensions: dim_course, dim_student, dim_activity_type
-- Facts: fact_student_course, fact_daily_activity
-- Audit: data_quality_report

CREATE TABLE IF NOT EXISTS dim_course (
    code_module VARCHAR(16) NOT NULL,
    code_presentation VARCHAR(16) NOT NULL,
    module_presentation_length INTEGER NOT NULL,
    PRIMARY KEY (code_module, code_presentation)
);

-- Contains only attributes verified invariant per id_student across all courses/presentations.
-- Course-varying attributes (age_band, num_of_prev_attempts, studied_credits) live in fact_student_course.
CREATE TABLE IF NOT EXISTS dim_student (
    id_student INTEGER NOT NULL,
    gender VARCHAR(8),
    region VARCHAR(64),
    highest_education VARCHAR(64),
    imd_band VARCHAR(32),
    disability VARCHAR(8),
    PRIMARY KEY (id_student)
);

CREATE TABLE IF NOT EXISTS dim_activity_type (
    activity_type_id INTEGER NOT NULL,
    activity_type VARCHAR(64) NOT NULL UNIQUE,
    PRIMARY KEY (activity_type_id)
);

CREATE TABLE IF NOT EXISTS fact_student_course (
    code_module VARCHAR(16) NOT NULL,
    code_presentation VARCHAR(16) NOT NULL,
    id_student INTEGER NOT NULL,
    age_band VARCHAR(32),
    num_of_prev_attempts INTEGER,
    studied_credits INTEGER,
    date_registration INTEGER,
    date_unregistration INTEGER,
    final_result VARCHAR(32) NOT NULL,
    active_days INTEGER NOT NULL,
    total_clicks INTEGER NOT NULL,
    distinct_sites_used INTEGER NOT NULL,
    distinct_activity_types_used INTEGER NOT NULL,
    first_activity_day INTEGER,
    last_activity_day INTEGER,
    max_inactivity_gap INTEGER,
    clicks_oucontent INTEGER NOT NULL,
    clicks_forumng INTEGER NOT NULL,
    clicks_quiz INTEGER NOT NULL,
    clicks_homepage INTEGER NOT NULL,
    clicks_subpage INTEGER NOT NULL,
    clicks_resource INTEGER NOT NULL,
    clicks_ouwiki INTEGER NOT NULL,
    clicks_url INTEGER NOT NULL,
    clicks_other INTEGER NOT NULL,
    first_assessment_submitted BOOLEAN NOT NULL,
    first_assessment_banked BOOLEAN NOT NULL,
    first_assessment_score DOUBLE PRECISION,
    first_assessment_late BOOLEAN,
    first_assessment_days_late INTEGER,
    submitted_assessments_count INTEGER NOT NULL,
    has_submitted_assessment BOOLEAN NOT NULL,
    late_submissions_count INTEGER NOT NULL,
    has_late_submission BOOLEAN NOT NULL,
    banked_assessments_count INTEGER NOT NULL,
    PRIMARY KEY (code_module, code_presentation, id_student),
    FOREIGN KEY (code_module, code_presentation)
        REFERENCES dim_course (code_module, code_presentation),
    FOREIGN KEY (id_student)
        REFERENCES dim_student (id_student)
);

-- Grain: one row per (code_module, code_presentation, id_student, date, activity_type_id).
-- final_result is intentionally omitted and joined from fact_student_course.
CREATE TABLE IF NOT EXISTS fact_daily_activity (
    code_module VARCHAR(16) NOT NULL,
    code_presentation VARCHAR(16) NOT NULL,
    id_student INTEGER NOT NULL,
    date INTEGER NOT NULL,
    activity_type_id INTEGER NOT NULL,
    total_clicks INTEGER NOT NULL,
    resource_count INTEGER NOT NULL,
    PRIMARY KEY (code_module, code_presentation, id_student, date, activity_type_id),
    FOREIGN KEY (code_module, code_presentation, id_student)
        REFERENCES fact_student_course (code_module, code_presentation, id_student),
    FOREIGN KEY (activity_type_id)
        REFERENCES dim_activity_type (activity_type_id)
);

CREATE TABLE IF NOT EXISTS data_quality_report (
    table_name VARCHAR(64) NOT NULL,
    check_name VARCHAR(128) NOT NULL,
    category VARCHAR(64) NOT NULL,
    affected_rows BIGINT NOT NULL,
    total_rows BIGINT NOT NULL,
    affected_pct DOUBLE PRECISION NOT NULL,
    action_taken TEXT NOT NULL,
    details TEXT,
    PRIMARY KEY (table_name, check_name)
);

-- Phase 2 behavioral profiles (first 60 days, enrolled cohort).
-- Zero-activity students (active_days_60 = 0) are stored separately with cluster_id = -1.
CREATE TABLE IF NOT EXISTS student_profiles (
    code_module VARCHAR(16) NOT NULL,
    code_presentation VARCHAR(16) NOT NULL,
    id_student INTEGER NOT NULL,
    cluster_id INTEGER NOT NULL,
    profile_label VARCHAR(64) NOT NULL,
    is_active_60 BOOLEAN NOT NULL,
    active_days_60 INTEGER NOT NULL,
    total_clicks_60 INTEGER NOT NULL,
    clicks_per_active_day_60 DOUBLE PRECISION NOT NULL,
    distinct_activity_types_60 INTEGER NOT NULL,
    share_oucontent_60 DOUBLE PRECISION NOT NULL,
    share_forumng_60 DOUBLE PRECISION NOT NULL,
    share_quiz_60 DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (code_module, code_presentation, id_student),
    FOREIGN KEY (code_module, code_presentation, id_student)
        REFERENCES fact_student_course (code_module, code_presentation, id_student)
);

-- Phase 3 early-warning outputs (day-28 model trained on 2013, scored once on 2014).
CREATE TABLE IF NOT EXISTS early_warning_predictions (
    code_module VARCHAR(16) NOT NULL,
    code_presentation VARCHAR(16) NOT NULL,
    id_student INTEGER NOT NULL,
    final_result VARCHAR(32) NOT NULL,
    is_at_risk INTEGER NOT NULL,
    risk_probability DOUBLE PRECISION NOT NULL,
    predicted_at_risk INTEGER NOT NULL,
    risk_level VARCHAR(16) NOT NULL,
    outcome_class VARCHAR(4) NOT NULL,
    in_top20_of_presentation BOOLEAN NOT NULL,
    is_unseen_module_2014 BOOLEAN NOT NULL,
    is_returning_student BOOLEAN NOT NULL,
    active_days_28 INTEGER NOT NULL,
    submitted_assessments_28 INTEGER NOT NULL,
    missed_due_assessment_28 INTEGER NOT NULL,
    mean_score_28 DOUBLE PRECISION,
    PRIMARY KEY (code_module, code_presentation, id_student),
    FOREIGN KEY (code_module, code_presentation, id_student)
        REFERENCES fact_student_course (code_module, code_presentation, id_student)
);

CREATE TABLE IF NOT EXISTS early_warning_metrics (
    method VARCHAR(32) NOT NULL,
    method_label VARCHAR(64) NOT NULL,
    is_selected_model BOOLEAN NOT NULL,
    slice VARCHAR(64) NOT NULL,
    is_main_slice BOOLEAN NOT NULL,
    n INTEGER NOT NULL,
    n_at_risk INTEGER NOT NULL,
    base_rate DOUBLE PRECISION NOT NULL,
    threshold DOUBLE PRECISION,
    tp INTEGER NOT NULL,
    fp INTEGER NOT NULL,
    fn INTEGER NOT NULL,
    tn INTEGER NOT NULL,
    alert_rate DOUBLE PRECISION NOT NULL,
    precision_score DOUBLE PRECISION,
    recall_score DOUBLE PRECISION,
    f1_score DOUBLE PRECISION,
    roc_auc DOUBLE PRECISION,
    pr_auc DOUBLE PRECISION,
    top20_n INTEGER NOT NULL,
    top20_true_at_risk INTEGER NOT NULL,
    top20_precision DOUBLE PRECISION,
    top20_recall DOUBLE PRECISION,
    PRIMARY KEY (method, slice)
);

CREATE INDEX IF NOT EXISTS idx_fsc_final_result
    ON fact_student_course (final_result);
CREATE INDEX IF NOT EXISTS idx_fsc_student
    ON fact_student_course (id_student);
CREATE INDEX IF NOT EXISTS idx_fda_activity_type
    ON fact_daily_activity (activity_type_id);
CREATE INDEX IF NOT EXISTS idx_fda_date
    ON fact_daily_activity (date);
CREATE INDEX IF NOT EXISTS idx_sp_cluster
    ON student_profiles (cluster_id);
