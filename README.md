# Student Learning Analytics

End-to-end learning analytics pipeline built on the Open University Learning Analytics Dataset (OULAD) using PySpark, Parquet, PostgreSQL, SQL, Python, and Power BI.

## Dataset

- **Source:** [Open University Learning Analytics Dataset (OULAD)](https://archive.ics.uci.edu/dataset/349) — Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017), *Scientific Data*, [10.1038/sdata.2017.171](https://doi.org/10.1038/sdata.2017.171)
- **License:** CC BY 4.0
- **Scale:** 7 raw CSV files (~443 MB uncompressed), 32,593 student-course registrations (28,785 unique students), 22 course presentations, 173,912 assessment submissions, and 10,655,280 VLE interaction records.

## Pipeline Architecture (Stage 1)

```text
UCI OULAD ZIP (7 CSVs, 443 MB)
        │
        ▼  src/download.py (idempotent fetch & row-count check)
   data/raw/*.csv
        │
        ▼  PySpark (src/schemas.py, src/quality.py, src/transform.py)
        │  - Explicit StructType schemas (? -> NULL, no inferSchema)
        │  - 40 transparent data-quality checks (no silent row drops)
        │  - Clean & star-schema Parquet outputs (~29 MB / ~27 MB)
        ▼
  PostgreSQL 16 Star Schema (sql/schema.sql, src/load.py)
        ├── dim_course (22 rows)
        ├── dim_student (28,785 unique students — invariant attributes only)
        ├── dim_activity_type (20 resource types)
        ├── fact_student_course (32,593 student-course rows)
        ├── fact_daily_activity (5,404,406 daily student-resource rows)
        └── data_quality_report (40 audit rows)
```

### Key Modeling & Data-Quality Decisions

- **Registration vs. student grain:** One row in `studentInfo` is a student-course registration (`code_module + code_presentation + id_student`), not a unique student. Profiling showed `age_band` (72 students), `num_of_prev_attempts` (1,403), and `studied_credits` (1,149) vary across courses for the same student; these live in `fact_student_course`, while `dim_student` stores only verified invariant attributes (`gender`, `region`, `highest_education`, `imd_band`, `disability`).
- **Daily VLE grain:** `fact_daily_activity` aggregates raw `studentVle` (10,655,280 rows) to `(code_module, code_presentation, id_student, date, activity_type_id)` (5,404,406 rows) with `total_clicks` and `resource_count` (distinct `id_site` count). `final_result` is omitted here and joined from `fact_student_course`.
- **Exact duplicates in `studentVle`:** 787,170 excess exact duplicate rows (642,613 groups, 1,262,036 clicks = 3.19% of 39,605,099 total clicks) cannot be conclusively distinguished from separate same-day sessions with identical click counts; they are kept by default and logged in `data_quality_report`.
- **Banked & missing assessments:** 1,909 rows with `is_banked = 1` (transferred from prior presentations) are excluded from `first_assessment_score` and late-submission metrics and tracked separately in `banked_assessments_count`. Non-submissions remain `NULL` (never imputed to `0`) with explicit boolean flags (`first_assessment_submitted`, `has_submitted_assessment`). Students with zero VLE interactions (3,365 registrations) receive `active_days = 0`, `total_clicks = 0`, and `max_inactivity_gap = NULL`.

See the full 40-check audit table in [docs/data-quality.md](docs/data-quality.md).

## Quick Start

Only Docker Desktop (with Docker Compose) is required—no local Java or Hadoop setup is needed.

1. Create your local environment file:

```bash
cp .env.example .env
```

2. Build and start PostgreSQL and PySpark containers:

```bash
docker compose up -d --build
```

3. Download and verify the 7 OULAD CSV files into `data/raw/`:

```bash
docker compose exec spark python -m src.download
```

4. Run the PySpark ETL pipeline (Parquet export + idempotent PostgreSQL load):

```bash
docker compose exec spark python -m src.pipeline
```

5. Run linting and tests (uses hand-calculated synthetic data; does not require full OULAD download):

```bash
docker compose exec spark ruff check src tests
docker compose exec spark pytest
```

## Project Roadmap

- **Stage 1 (Completed locally):** Reproducible Docker Compose environment, OULAD ingestion, explicit schemas, data quality audit, Parquet outputs, PostgreSQL star schema, pytest suite, and GitHub Actions CI.
- **Stage 2 (Planned):** SQL analysis of behavioral questions, hypothesis tests with effect sizes, and K-Means student profiles.
- **Stage 3 (Planned):** 28-day leak-free early warning model in Spark ML and Power BI reporting views.
