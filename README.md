# Student Learning Analytics

This project processes the Open University Learning Analytics Dataset (OULAD) with PySpark, Parquet, and PostgreSQL to answer five behavioral and early-warning questions across 32,593 student-course registrations (28,785 unique students) and 10,655,280 daily VLE interaction records. It combines SQL analysis, statistical hypothesis testing, Spark ML clustering and classification, and a 4-page Power BI Desktop report backed by PostgreSQL views.

![Power BI Report — Overview](docs/figures/powerbi_overview.png)

## Key Questions and Findings

| # | Question | Verified Finding | Details |
|---|---|---|---|
| **1** | **Consistency vs. volume:** Do frequent low-click logins outperform infrequent high-click bursts? | **Small difference (+4.4 pp).** In the 60-day enrolled cohort (`n = 26,268`), High Frequency / Low Volume passed at **64.5%** vs. **60.1%** for Low Frequency / High Volume (22-presentation CMH OR = **1.21**, $p = 0.005$, Cramér's $V = 0.045$). The larger gap is between high-both (**75.6%**) and low-both (**39.6%**). | [docs/analysis-findings.md](docs/analysis-findings.md#question-1-consistency-vs-volume) |
| **2** | **Resource usage:** Which VLE resources separate passing from non-passing students? | Passing students record more raw clicks across all 9 resource groups ($r_{rb} = +0.152$ to $+0.370$). By **relative click share**, they spend modestly more on wikis (`ouwiki`, $+0.157$), forums (`forumng`, $+0.148$), quizzes ($+0.088$), and course content ($+0.071$), while non-passing students have slightly higher shares on navigation and static pages (`subpage` $-0.131$, `homepage` $-0.087$, `resource` $-0.086$). | [docs/analysis-findings.md](docs/analysis-findings.md#question-2-resource-usage) |
| **3** | **First assessment behavior:** How strongly do first score and timeliness relate to passing? | **Moderate association.** Passing students score a median **10 points higher** (80 vs. 70, $r_{rb} = +0.332$, Spearman $\rho = +0.314$). Across the 19 mixed TMA presentations, on-time submitters pass at **68.0%** vs. **38.9%** for late submitters (CMH OR = **3.51**), while banked transfers pass at **32.1%** and non-submitters at **5.5%** (across all 22 presentations: **32.7%** banked, **6.3%** non-submitters). | [docs/analysis-findings.md](docs/analysis-findings.md#question-3-first-assessment-behavior) |
| **4** | **Student profiles:** What behavioral groups emerge from K-Means clustering? | Within-course standardized K-Means (`k = 4`, Silhouette = **0.347**, moderate-to-weak separation) identifies **Active Forum Learners** (**73.6%** pass), **Content-Focused** (**58.3%**), **Quiz-Focused** (**57.4%**), and **Low-Engagement** (**44.9%**), plus a separate **No Early Activity** group (`n = 544`, **8.8%** pass; active-cluster Cramér's $V = 0.225$). | [docs/analysis-findings.md](docs/analysis-findings.md#question-4-student-behavioral-profiles-k-means) |
| **5** | **Early warning (day 28):** Can at-risk students be flagged after four weeks? | **Modest ranking gain.** Trained on 2013 (`n = 11,799`) and tested once on 2014 (`n = 15,630`, base risk **43.6%**), Logistic Regression reaches **ROC-AUC = 0.730** (vs. **0.664** for a single active-days rule and **0.500** baseline). In the highest-risk **20%** (`n = 3,126`), **73.0%** are truly at risk (vs. **63.7%** single rule, **43.6%** baseline). At the F1 threshold (`p >= 0.355`), it catches **77.5%** of at-risk students with **57.3%** precision (**2014B**: 0.765 AUC; **2014J**: 0.708; unseen module **`CCC`**: 0.804). | [docs/early-warning-findings.md](docs/early-warning-findings.md) |

## Power BI Report

The 4-page report connects directly to six PostgreSQL reporting views (`sql/powerbi_views.sql`, also exported as CSVs). Full PDF export: [docs/powerbi-report.pdf](docs/powerbi-report.pdf).

### Behavior and Outcomes (Questions 1–3)
*Note: "Pass Rate by First Assessment Status (19 Presentations)" excludes the three CMA-first presentations with 100% post-due timestamps, showing 68.0% On Time, 38.9% Late, 32.1% Banked, and 5.5% Not Submitted (all 22 presentations: 32.7% Banked and 6.3% Not Submitted).*

![Power BI Report — Behavior and Outcomes](docs/figures/powerbi_behavior.png)

### Student Profiles (Question 4)

![Power BI Report — Student Profiles](docs/figures/powerbi_profiles.png)

### Early-Warning Model (Question 5, 2014 Test)

![Power BI Report — Early Warning](docs/figures/powerbi_early_warning.png)

## Pipeline Flow

```text
UCI OULAD ZIP (7 CSVs, ~443 MB, 10,900,970 raw rows)
        │
        ▼  src/download.py (idempotent fetch & row-count check)
   data/raw/*.csv
        │
        ▼  PySpark ETL (src/schemas.py, src/quality.py, src/transform.py)
        │  - Explicit StructType schemas (? -> NULL, no inferSchema)
        │  - 40 data-quality checks logged without silent row drops
        │  - Snappy Parquet outputs (clean: ~29 MB, star schema: ~27 MB)
        ▼
  PostgreSQL 16 Star Schema (sql/schema.sql, src/load.py)
        ├── Dimensions: dim_course (22), dim_student (28,785), dim_activity_type (20)
        ├── Facts: fact_student_course (32,593), fact_daily_activity (5,404,406)
        └── Audit: data_quality_report (40)
        │
        ├──► Phase 2 (sql/*.sql, src/analysis.py, src/clustering.py, src/run_phase2.py)
        │      - Q1–Q3 SQL + SciPy tests (60-day cohort, n = 26,268)
        │      - Q4 Spark ML K-Means -> student_profiles (26,268)
        │
        └──► Phase 3 (src/early_warning.py, src/powerbi_prep.py, src/run_phase3.py)
               - Q5 day-28 Spark ML (2013 -> 2014) -> early_warning_predictions (15,630),
                 early_warning_metrics (35)
               - 6 Power BI views (sql/powerbi_views.sql) & CSV exports -> Power BI Desktop
```

## Data Model and Key Decisions

- **Registration vs. student grain:** One row in `studentInfo` is a student-course registration (`code_module, code_presentation, id_student`). Because `age_band` (72 students), `num_of_prev_attempts` (1,403), and `studied_credits` (1,149) vary across terms for the same student, they live in `fact_student_course`, while `dim_student` keeps only verified invariant attributes.
- **Daily VLE grain and duplicates:** `fact_daily_activity` aggregates 10,655,280 raw `studentVle` rows to 5,404,406 daily student-resource rows while preserving all 39,605,099 clicks. Exact duplicate rows (787,170 excess rows, 3.19% click impact) are kept and logged because they cannot be separated from equal-click same-day sessions.
- **Banked and missing assessments:** The 1,909 `is_banked = 1` transferred scores are separated from current-term first-assessment metrics; missing scores remain `NULL` (never filled with `0`). Full 40-check audit: [docs/data-quality.md](docs/data-quality.md).
- **Fixed observation windows and leakage control:** Questions 1–4 use a 60-day enrolled cohort (`n = 26,268`; 6,325 excluded). Question 5 recomputes 14 features strictly from days `<= 28` (`n = 27,429`; 5,164 excluded), excludes personal/demographic fields (`gender`, `disability`, `region`, `imd_band`, `highest_education`, `age_band`) and `code_module`, fits all preprocessing, selection, and thresholds on 2013 only, and verifies invariance to post-day-28 mutations in `tests/test_early_warning.py`.
- **Power BI layer:** Six views (`v_pbi_dim_course` 22, `v_pbi_student_course_overview` 32,593, merged `v_pbi_cohort_60` 26,268, `v_pbi_resource_usage_60` 18, `v_pbi_early_warning_predictions` 15,630, `v_pbi_early_warning_metrics` 25) avoid loading 5.4M daily rows into Power BI Desktop.

## Setup and Reproduction

Only Docker Desktop (with Docker Compose) is required—no local Java, Spark, or PostgreSQL installation is needed.

1. Create the local environment file (change `POSTGRES_PASSWORD` if desired; if Docker Desktop has limited free RAM, add `SPARK_DRIVER_MEMORY=2g` in `.env` and re-run `docker compose up -d` if containers are already running):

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

4. Run the PySpark ETL pipeline (Parquet export and idempotent PostgreSQL load):

```bash
docker compose exec spark python -m src.pipeline
```

5. Run SQL cross-validation, hypothesis tests, K-Means profiling, and Q1–Q4 figures:

```bash
docker compose exec spark python -m src.run_phase2
```

6. Train and evaluate the day-28 early-warning model, create Power BI views, and export CSVs to `data/processed/powerbi/`:

```bash
docker compose exec spark python -m src.run_phase3
```

7. Run linting and unit tests (uses hand-calculated synthetic data; does not require the full OULAD download):

```bash
docker compose exec spark ruff check src tests
docker compose exec spark pytest
```

## Limitations

- **Observational data only:** All statistical findings and model weights reflect associations, not causal effects.
- **CMA late-submission artifact:** Three presentations whose first scheduled assessment is a `CMA` (`CCC 2014B`, `CCC 2014J`, `DDD 2013B`, `n = 3,773`) show 100% of submitters with `date_submitted > due_date`, which is likely a recording artifact rather than individual lateness.
- **Day-28 grading assumption and score-scale shift:** OULAD has `date_submitted` but no `date_graded`. If assessment scores are unavailable on day 28, 2014 ROC-AUC drops from **0.730** to **0.695** (F1 from **0.659** to **0.635**, close to the single active-days rule at **0.629**), though top-20% precision remains **71.4%**. In addition, post-hoc error analysis showed that a `weight = 0` TMA in `BBB 2014J` switched to `{1, 100}` coding, causing 98.4% of top-5% false positives and lowering full-model PR-AUC to **0.635** vs. **0.666** without scores ([docs/early-warning-findings.md](docs/early-warning-findings.md#7-post-hoc-error-analysis)).
- **Single institution and 2013–2014 scope:** The early-warning model was evaluated on one university's 2013–2014 terms and may not generalize to other institutions or platforms. Furthermore, `2014B` started before `2013J` ended, so only `2014J` (**0.708** ROC-AUC) is strictly prospective.

## Dataset Source and License

- **Dataset:** [Open University Learning Analytics Dataset (OULAD)](https://archive.ics.uci.edu/dataset/349) — Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017), *Scientific Data*, [10.1038/sdata.2017.171](https://doi.org/10.1038/sdata.2017.171).
- **Dataset License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
