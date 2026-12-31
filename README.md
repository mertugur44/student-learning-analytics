
# Student Learning Analytics

Student Learning Analytics is an end-to-end data analytics project that examines student learning behavior, academic performance, and early indicators of academic risk using the Open University Learning Analytics Dataset (OULAD).

The project combines PySpark ETL, PostgreSQL data warehousing, statistical hypothesis testing, machine learning, and Power BI reporting to analyze **32,593 student-course registrations, 28,785 unique students, and 10,655,280 online activity records**.

## Power BI Report Preview

The four-page Power BI Desktop report connects directly to six PostgreSQL reporting views, presenting academic outcomes, learning behavior, student profiles, and early-warning predictions.

### Overview

![Power BI Overview](docs/screenshots/powerb1.png)

### Learning Behavior and Academic Outcomes

![Learning Behavior](docs/screenshots/powerb2.png)

### Student Profiles

![Student Profiles](docs/screenshots/powerb3.png)

### Early Warning and Risk Analysis

![Early Warning](docs/screenshots/powerb4.png)

[View the complete Power BI report (PDF)](docs/powerbi-report.pdf)

## Key Questions and Findings

| Research Question | Findings |
|---|---|
| Is studying frequently better than studying intensively at once? | Students with high login frequency and low click volume achieved a **64.5%** pass rate, compared with **60.1%** for low-frequency, high-volume students. Combining both achieved **75.6%**, while low engagement in both resulted in **39.6%**. |
| Which learning resources do successful students use more? | Passing students recorded more clicks across every resource type, with the clearest relative differences in wiki and forum usage. |
| Does the first assessment indicate academic outcomes? | On-time submitters achieved a **68.0%** pass rate, late submitters **38.9%**, and non-submitters **5.5%**, across 19 course presentations. |
| Can students be grouped by learning behavior? | K-Means identified four active behavioral profiles, with pass rates ranging from **44.9% to 73.6%**. Students with no early activity formed a separate group with an **8.8%** pass rate. |
| Can academically at-risk students be identified after four weeks? | Among the 20% ranked most at risk, **73 out of 100** were genuinely at risk, compared with 64 using a simple activity rule and 44 using the overall cohort baseline. |

Detailed statistical tests, effect sizes, and sensitivity analyses:

- [Learning Behavior Analysis](docs/analysis-findings.md)
- [Early Warning Analysis](docs/early-warning-findings.md)

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.11 |
| Data Processing | Apache Spark, PySpark 3.5.5 |
| Data Storage | Apache Parquet, Snappy Compression |
| Database | PostgreSQL 16 |
| Data Warehousing | Star Schema, JDBC, ETL |
| Analytical SQL | CTEs, Window Functions, Percentile Functions |
| Statistical Analysis | NumPy, Pandas, SciPy |
| Machine Learning | Spark ML, K-Means, Logistic Regression, Gradient-Boosted Trees |
| Data Visualization | Power BI Desktop, Matplotlib, Seaborn |
| Testing and Code Quality | pytest, Ruff |
| Infrastructure and CI | Docker, Docker Compose, GitHub Actions |

## System Architecture

```mermaid
flowchart TD
    A["OULAD Dataset<br/>7 CSV Files"] --> B["PySpark ETL"]
    B --> C["Schema Validation<br/>40 Data Quality Checks"]
    C --> D["Parquet Storage"]
    D --> E["PostgreSQL Star Schema"]

    E --> F["Analytical SQL"]
    E --> G["Statistical Analysis"]
    E --> H["K-Means Clustering"]
    E --> I["Day-28 Early Warning Model"]

    F --> J["PostgreSQL Reporting Views"]
    G --> J
    H --> J
    I --> J

    J --> K["Power BI Desktop"]
    J --> L["CSV Exports"]
    K --> M["PDF Report"]
```

## Data Engineering and Data Model

The ETL pipeline processes seven OULAD CSV files using explicit PySpark schemas, validates data quality, generates compressed Parquet outputs, and loads analytical tables into PostgreSQL.

### Star Schema

| Table | Purpose | Records |
|---|---|---:|
| `dim_course` | Course and presentation dimensions | 22 |
| `dim_student` | Unique student attributes | 28,785 |
| `dim_activity_type` | Learning resource categories | 20 |
| `fact_student_course` | Student-course registrations and derived features | 32,593 |
| `fact_daily_activity` | Aggregated daily learning activity | 5,404,406 |
| `student_profiles` | Behavioral profiles | 26,268 |
| `early_warning_predictions` | Predictions for the 2014 test cohort | 15,630 |

### Key Engineering Decisions

- **Explicit schema validation:** Defined Spark schemas without automatic type inference and standardized missing values as `NULL`.
- **Data aggregation:** Reduced 10,655,280 raw activity records to 5,404,406 daily records while preserving all 39,605,099 clicks.
- **Data integrity:** Separated student-level attributes from registration-level attributes to prevent inconsistencies across academic terms.
- **Transparent quality auditing:** Logged duplicate records, missing values, transferred assessments, and other data quality findings without silently discarding ambiguous records.
- **Idempotent loading:** Verified that repeated pipeline executions produce identical database row counts.
- **Reporting optimization:** Created six PostgreSQL views to support Power BI without loading millions of daily activity records directly.

[View the complete data quality audit](docs/data-quality.md)

## Statistical Analysis and Machine Learning

### Learning Behavior Analysis

The behavioral analysis uses a fixed 60-day observation window covering 26,268 student-course registrations.

Statistical methods include:

- Pearson's chi-square and Fisher's exact tests
- Cochran–Mantel–Haenszel stratified analysis
- Mann–Whitney U tests with Holm–Bonferroni correction
- Spearman correlation
- Effect size and sensitivity analysis

SQL results were cross-validated against PySpark outputs.

### Student Behavioral Profiles

K-Means clustering identifies four active learning profiles using five behavioral features standardized within each course presentation.

| Student Profile | Description |
|---|---|
| Active Forum Learners | Frequent participation in discussion forums |
| Content-Focused | Greater engagement with learning materials |
| Quiz-Focused | Greater engagement with quizzes |
| Low-Engagement | Limited interaction with learning resources |
| No Early Activity | Students without early online activity, analyzed separately from K-Means |

The selected four-cluster model achieved a Silhouette Score of **0.3467**, indicating modest cluster separation.

### Early Warning Model

The early-warning pipeline estimates academic risk using information available within the first 28 days.

- Training data: 2013 academic presentations
- Test data: 2014 academic presentations
- Feature selection and preprocessing fitted exclusively on training data
- Student-grouped five-fold cross-validation
- Comparison of Logistic Regression, Gradient-Boosted Trees, and a simple activity-based rule
- Exclusion of demographic attributes and course identifiers from model features
- Automated checks against post-day-28 feature leakage

Logistic Regression was selected because the more complex model did not achieve the predefined minimum improvement in cross-validation ROC-AUC.

## Testing and Validation

| Metric | Verified Result |
|---|---|
| Automated Tests | 29/29 passed |
| Data Quality Audit | 40 checks |
| Activity Record Aggregation | 49.28% fewer rows, with all clicks preserved |
| Early Warning ROC-AUC | 0.730 on 2014 test data |
| Precision Among the Top 20% At-Risk Group | 73.0%, compared with 64% for the activity-based rule and 44% for the cohort baseline |

Additional validation includes:

- SQL and PySpark result cross-validation
- Repeated ETL execution and row-count consistency checks
- Power BI reporting values verified against PostgreSQL results
- Clean-clone installation and end-to-end pipeline reproduction
- Automated linting and testing through GitHub Actions

## Getting Started

### Prerequisites

- Docker Desktop
- Docker Compose
- Power BI Desktop (optional, for interactive reporting)

No local Java, Spark, or PostgreSQL installation is required.

### 1. Clone the Repository

```bash
git clone https://github.com/mertugur44/student-learning-analytics.git
cd student-learning-analytics
```

### 2. Configure the Environment

```bash
cp .env.example .env
```

For Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

If Docker has limited available memory, set `SPARK_DRIVER_MEMORY=2g` in the `.env` file.

### 3. Start the Environment

```bash
docker compose up -d --build
```

### 4. Download the Dataset

```bash
docker compose exec spark python -m src.download
```

### 5. Run the ETL Pipeline

```bash
docker compose exec spark python -m src.pipeline
```

### 6. Run Behavioral and Statistical Analysis

```bash
docker compose exec spark python -m src.run_phase2
```

### 7. Run Early Warning Analysis and Prepare Power BI Data

```bash
docker compose exec spark python -m src.run_phase3
```

This step trains and evaluates the early-warning model, creates PostgreSQL reporting views, and exports CSV files to `data/processed/powerbi/`.

### 8. Run Tests and Code Quality Checks

```bash
docker compose exec spark ruff check src tests
docker compose exec spark pytest
```

The automated tests use synthetic data and do not require the complete OULAD dataset.

### 9. Stop the Environment

```bash
docker compose down
```

## Limitations

- **Observational data:** Statistical findings describe associations rather than causal relationships.
- **Assessment recording artifacts:** Three CMA-first course presentations contain anomalous submission timestamps. The first-assessment comparison in the Power BI report excludes these presentations.
- **Assessment score availability:** OULAD records submission dates but not grading dates. Excluding assessment scores reduces the 2014 ROC-AUC from 0.730 to 0.695, while top-20% precision remains 71.4%.
- **Score-scale changes:** Post-hoc analysis identified a grading-scale change in BBB 2014J that affected false-positive predictions. The full-model PR-AUC was 0.635, compared with 0.666 without assessment scores.
- **Generalizability:** The dataset represents one institution during 2013–2014. Results may not generalize to other educational environments.
- **Temporal evaluation:** Because 2014B began before 2013J ended, only 2014J represents a strictly prospective evaluation, achieving a ROC-AUC of 0.708.

## Dataset Source and License

- **Dataset:** [Open University Learning Analytics Dataset (OULAD)](https://archive.ics.uci.edu/dataset/349)
- **Publication:** Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics Dataset. Scientific Data. [DOI: 10.1038/sdata.2017.171](https://doi.org/10.1038/sdata.2017.171)
- **Dataset License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

## Project Status

The data pipeline, analytical models, and Power BI report were developed and validated in a local environment. The report is available through screenshots and a PDF export; it is not deployed to Power BI Service.

## Author

Mert Uğur
