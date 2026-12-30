# Phase 2 Analysis Findings (Questions 1–4)

Reproducible analysis of the Open University Learning Analytics Dataset (OULAD) answering Questions 1–4 via PostgreSQL SQL queries (`sql/`), Python statistical tests (`src/analysis.py`), and Spark ML behavioral clustering (`src/clustering.py`). All SQL summaries were cross-validated against independent PySpark calculations on `data/processed/star/` Parquet outputs (`0` discrepancies).

## Common Cohort & Fairness Controls

To prevent early withdrawals from artificially inflating engagement–outcome relationships (exposure-time bias), all analyses use a fixed **first 60-day observation window (`date <= 60`, including valid pre-course VLE access)** restricted to student-course registrations still enrolled at day 60:

`((date_unregistration IS NULL AND final_result <> 'Withdrawn') OR date_unregistration > 60)`

| Cohort Status | Registrations | % of Total | Unique Students | Passed (`Pass`/`Distinction`) | Pass Rate |
|---|---:|---:|---:|---:|---:|
| Included (enrolled at day 60) | 26,268 | 80.59% | 23,907 | 15,385 | 58.57% |
| Excluded: unregistered on or before day 60 (`<= 60`) | 6,232 | 19.12% | 5,769 | 0 | 0.00% |
| Excluded: `Withdrawn` with missing `date_unregistration` | 93 | 0.29% | 93 | 0 | 0.00% |
| **Total (`fact_student_course`)** | **32,593** | **100.00%** | **28,785** | **15,385** | **47.20%** |

- **Total excluded:** **6,325 / 32,593 (19.41%)**. Of the 9 source-anomaly records with `final_result <> 'Withdrawn'` and non-null `date_unregistration` (`docs/data-quality.md` check #15), 8 had `date_unregistration <= 60` and were excluded under the uniform cutoff rule; 1 had `date_unregistration > 60` and remained in the cohort.
- **Repeated-student independence check:** Because 32,593 registrations come from 28,785 unique students (26,268 cohort rows from 23,907 unique students), standard tests assume independent observations and may slightly narrow confidence intervals. Every hypothesis test below is re-run on a deterministic **single-registration-per-student** subset (chronologically earliest `code_presentation`, then `code_module`).
- **Pre-registered protocol:** All hypotheses, group definitions, statistical tests, and effect sizes were fixed before viewing test results ($\alpha = 0.05$, two-sided).

---

## Question 1: Consistency vs. Volume

**Question:** Do students who log in frequently with lower total clicks perform differently from students who log in infrequently with higher total clicks?

**How it was measured:** Within each of the 22 `(code_module, code_presentation)` cohorts (`sql/q1_consistency_vs_volume.sql`), separate medians (`PERCENTILE_CONT(0.5)`) were computed for `active_days_60` (frequency) and `total_clicks_60` (volume) to control for course scale differences, creating 4 groups. Primary hypothesis test: Pearson $\chi^2$ (two-sided) comparing **High Frequency / Low Volume** vs. **Low Frequency / High Volume**, paired with a 22-stratum Cochran–Mantel–Haenszel (CMH) test to control for course presentation pass-rate differences.

| Behavior Group (Within-Course Medians, 0–60d) | Registrations | % Cohort | Unique Students | Passed | Pass Rate | Median Active Days | Median Clicks |
|---|---:|---:|---:|---:|---:|---:|---:|
| High Frequency / High Volume | 11,477 | 43.69% | 10,874 | 8,672 | 75.56% | 39.0 | 763.0 |
| **High Frequency / Low Volume** *(primary A)* | **2,045** | **7.79%** | **1,996** | **1,319** | **64.50%** | **29.0** | **298.0** |
| **Low Frequency / High Volume** *(primary B)* | **1,690** | **6.43%** | **1,674** | **1,016** | **60.12%** | **20.0** | **505.5** |
| Low Frequency / Low Volume | 11,056 | 42.09% | 10,307 | 4,378 | 39.60% | 11.0 | 152.0 |

![Q1 Consistency vs. Volume](figures/q1_consistency_vs_volume.png)

- **Main test (all cohort registrations, `n = 2,045` vs. `1,690`):** Pearson $\chi^2 = 7.58$, $p = 0.0059$; pass-rate difference **+4.38 pp** (64.50% vs. 60.12%), **OR = 1.21** (95% CI: 1.06–1.38), **Cramér's $V = 0.045$**.
- **Course-presentation stratified check (CMH, 22 strata):** $\chi^2_{\text{CMH}} = 7.86$, $p = 0.0051$, **common OR = 1.21** (95% CI: 1.06–1.39); High Frequency / Low Volume had higher pass rates in **15 of 22** presentations.
- **Single-student sensitivity (`n = 1,826` vs. `1,582`):** $\Delta = +4.24$ pp (65.12% vs. 60.87%), $\chi^2 = 6.56$, $p = 0.0105$, OR = 1.20 (95% CI: 1.04–1.38), Cramér's $V = 0.044$, CMH OR = 1.21 (15/22 strata). **Unchanged.**

**Answer:** Regular logins with lower click volume outperform infrequent high-click bursts by **4.4 percentage points** (64.5% vs. 60.1%, CMH OR = 1.21, $p = 0.005$). However, the effect size is **very small** (Cramér's $V = 0.045$), and the two off-diagonal groups together represent only 14.2% of the cohort; the dominant divide is between students high on both dimensions (75.6% pass) versus low on both (39.6% pass).

**Limitations:** Observational association only (cannot claim causal impact of study spacing). Median splits discretize continuous behavior and ignore *how* sessions are distributed within the 60-day window.

---

## Question 2: Resource Usage

**Question:** How do passing students differ from failing or later-withdrawing students in their use of forums, quizzes, course content, and other VLE resources?

**How it was measured:** In `sql/q2_resource_usage.sql`, each of the 9 resource buckets (`oucontent`, `forumng`, `quiz`, `homepage`, `subpage`, `resource`, `ouwiki`, `url`, `other`) was evaluated during days `<= 60` **only on course presentations where that resource was active**, preventing courses without quizzes or wikis from biasing medians toward zero. Because raw clicks are right-skewed and zero-inflated, **Passed (`Pass`/`Distinction`)** vs. **Not Passed (`Fail`/`Withdrawn >60d`)** were compared using two-sided **Mann–Whitney U** tests with **Holm–Bonferroni** adjustment and **rank-biserial correlation ($r_{rb}$)** on both total clicks and **relative click share** (`resource_clicks / total_clicks_60` among active students) to separate resource focus from overall volume.

| Resource | Courses | Median Clicks (Passed) | Median Clicks (Not Passed) | Median Clicks (`Fail` / `Wd >60d`) | Clicks $r_{rb}$ ($p_{\text{Holm}}$) | Median Share Passed vs. Not Passed | Share $r_{rb}$ ($p_{\text{Holm}}$) | Single-Student Share $r_{rb}$ |
|---|---:|---:|---:|---|---:|---|---:|---:|
| `homepage` | 22 | 99.0 | 51.0 | 44.0 / 64.0 | +0.370 (<1e-300) | 21.1% vs. 22.4% | **-0.087** (1.2e-31) | -0.076 |
| `forumng` | 22 | 93.0 | 30.0 | 24.0 / 45.0 | +0.321 (<1e-300) | 18.9% vs. 14.4% | **+0.148** (2.4e-89) | +0.143 |
| `url` | 19 | 9.0 | 4.0 | 3.0 / 5.0 | +0.305 (<1e-300) | 1.5% vs. 1.5% | +0.029 (2.9e-04) | +0.007 *(n.s.)* |
| `quiz` | 15 | 69.0 | 19.0 | 15.0 / 40.0 | +0.269 (1.6e-228) | 11.8% vs. 9.2% | **+0.088** (1.9e-24) | +0.096 |
| `ouwiki` | 9 | 15.0 | 2.0 | 1.0 / 4.0 | +0.266 (1.7e-147) | 1.4% vs. 0.5% | **+0.157** (4.6e-51) | +0.145 |
| `oucontent` | 22 | 74.0 | 33.0 | 27.0 / 43.0 | +0.253 (5.1e-267) | 20.3% vs. 17.3% | **+0.071** (2.0e-21) | +0.067 |
| `subpage` | 22 | 38.0 | 22.0 | 19.0 / 30.0 | +0.231 (4.8e-224) | 9.1% vs. 10.8% | **-0.131** (3.7e-70) | -0.147 |
| `resource` | 22 | 14.0 | 9.0 | 8.0 / 11.0 | +0.222 (3.6e-206) | 3.2% vs. 4.0% | **-0.086** (3.9e-31) | -0.096 |
| `other` | 22 | 3.0 | 1.0 | 1.0 / 2.0 | +0.152 (7.0e-104) | 0.6% vs. 0.6% | +0.003 (0.663, *n.s.*) | -0.008 *(n.s.)* |

![Q2 Resource Usage](figures/q2_resource_usage.png)

**Answer:** In raw click volume, passing students interact substantially more with every single resource category ($r_{rb} = +0.15$ to $+0.37$), mostly reflecting higher total engagement. Once normalized by total clicks (relative share), passing students devote a modestly larger share to active learning and discussion resources—**wikis (`ouwiki`, $r_{rb} = +0.157$)**, **forums (`forumng`, $+0.148$)**, **quizzes ($+0.088$)**, and **course content ($+0.071$)**—whereas non-passing students spend a slightly higher share on navigation and static pages (`subpage` $-0.131$, `homepage` $-0.087$, `resource` $-0.086$). Single-student sensitivity confirms every core pattern (while `url` share becomes non-significant at $r_{rb} = +0.007$, $p_{\text{Holm}} = 0.557$).

**Limitations:** Click counts do not measure reading time or depth of comprehension; a student who downloads a PDF (`resource`) once and studies offline generates fewer clicks than one repeatedly browsing online pages. Share effects are all small ($|r_{rb}| \le 0.16$).

---

## Question 3: First Assessment Behavior

**Question:** How strongly are the first scheduled assessment score and late submission associated with final course outcome?

**How it was measured:** Evaluated on the 60-day enrolled cohort (`sql/q3_assessment_behavior.sql`), excluding `is_banked = 1` transferred scores (already filtered in Phase 1). Among 26,268 cohort registrations, **23,693 (90.20%)** submitted the first scheduled non-Exam assessment (18 with `NULL` score) and **2,575 (9.80%)** did not submit (**11.18%** pass rate, reported as context without imputing zeros).
- **Q3a (Score, `n = 23,675`):** Two-sided Mann–Whitney U ($r_{rb}$) comparing Passed vs. Not Passed, plus Spearman $\rho$ across the 4 ordinal outcomes (`Withdrawn < Fail < Pass < Distinction`).
- **Q3b (Timeliness, `n = 23,693`):** Pearson $\chi^2$ + 19-stratum CMH test comparing `Submitted On Time` (`n = 17,960`) vs. `Submitted Late` (`n = 5,733`).
- **Due-date > 60 sensitivity check:** Across all 22 presentations, **3 presentations (`GGG 2013J`, `GGG 2014B`, `GGG 2014J`)** have their first assessment due on **day 61** (1 day past the 60-day cutoff), affecting **2,400** cohort registrations (**2,036** submitted). Results were re-computed excluding `GGG`.

| Comparison | Main Cohort (All 22 Courses) | Excluding `due_date > 60` (`GGG`, -2,400 rows) | Single Student / Earliest Reg |
|---|---|---|---|
| **Q3a: Score (Passed vs. Not Passed)** | Median 80 vs. 70 (+10 pts), **$r_{rb} = +0.332$**, $p < 10^{-300}$ | Median 82 vs. 70 (+12 pts), **$r_{rb} = +0.351$**, $p < 10^{-300}$ | Median 80 vs. 70 (+10 pts), **$r_{rb} = +0.322$**, $p < 10^{-300}$ |
| **Q3a: Score vs. 4-level Outcome** | **Spearman $\rho = +0.314$**, $p < 10^{-300}$ | **Spearman $\rho = +0.338$**, $p < 10^{-300}$ | **Spearman $\rho = +0.305$**, $p < 10^{-300}$ |
| **Q3b: On Time vs. Late Pass Rate** | 67.96% vs. 50.44% (**+17.51 pp**), OR = **2.08**, $V = 0.156$ | 67.14% vs. 50.61% (**+16.54 pp**), OR = **1.99**, $V = 0.149$ | 68.30% vs. 49.75% (**+18.55 pp**), OR = **2.18**, $V = 0.159$ |
| **Q3b: Course-Stratified CMH** | **CMH OR = 3.51** (95% CI: 3.18–3.88), 19/19 strata | **CMH OR = 3.51** (95% CI: 3.16–3.90), 16/16 strata | **CMH OR = 3.51** (95% CI: 3.17–3.88), 19/19 strata |

![Q3 First Assessment Behavior](figures/q3_assessment_behavior.png)

**Answer:** Both first-assessment score and timeliness show moderate, highly consistent associations with passing. Passing students score a median of 10 points higher ($r_{rb} = +0.332$, Spearman $\rho = +0.314$), and on-time submitters pass at **68.0%** versus **50.4%** for late submitters (+17.5 pp; within-course stratified **CMH OR = 3.51**, favoring on-time submission in all 19 informative course presentations). Excluding the three `GGG` presentations (`due_date = 61`) and restricting to one registration per student leave all findings intact.

**Limitations:** **The first assessment score directly contributes to the final course grade**, introducing partial mathematical coupling (endogeneity) between predictor and outcome. In addition, 3 presentations had zero recorded late submissions (excluded from CMH strata), and late-submission policies vary by module and assessment type (`TMA` vs. `CMA`).

---

## Question 4: Student Behavioral Profiles (K-Means)

> **Status:** Profile names are temporary placeholders (`Cluster 0`–`Cluster 3`) pending user approval of final profile names.

**How it was measured:** Built in Spark ML (`src/clustering.py`) on the 60-day enrolled cohort (`n = 26,268`):
1. **Zero-activity separation:** **544** registrations (2.07% of cohort, 531 unique students) had zero VLE clicks during days `<= 60`. They were excluded from K-Means and retained as a separate group (`cluster_id = -1`, pass rate **8.82%**, Fail 77.94%).
2. **Feature parsimony (collinearity audit):** Candidate within-course z-scored correlations on the 25,724 active students showed strong redundancy among `log_total_clicks_60` ($r = 0.813$ with `active_days_60`, $r = 0.741$ with `log_clicks_per_day_60`), `activity_span_60` ($r = 0.617$ with `active_days_60`), `distinct_activity_types_60` ($r = 0.594$), and `share_homepage_60` ($r = -0.580$ with `log_clicks_per_day_60`). Dropping those left **5 low-collinearity features** (all pairwise $|r| \le 0.400$): `active_days_60`, `log_clicks_per_day_60`, `share_oucontent_60`, `share_forumng_60`, and `share_quiz_60`. `final_result` was strictly excluded from clustering.
3. **Within-course standardization:** Each feature was z-scored within `(code_module, code_presentation)` (with safe zero-variance guard `std = 0 -> z = 0.0`) before `VectorAssembler` → `StandardScaler` → `KMeans(seed=42)`, so profiles measure relative student behavior rather than course structure.
4. **Pre-registered $k$ selection rule:** Highest Silhouette score among $k \in \{2, 3, 4, 5, 6\}$ with smallest cluster share $\ge 5\%$.

| $k$ | Silhouette (`squaredEuclidean`) | Smallest Cluster (`n`) | Smallest Cluster (%) | Eligible ($\ge 5\%$) | Selected |
|---:|---:|---:|---:|:---:|:---:|
| 2 | 0.3320 | 9,786 | 38.04% | Yes | |
| 3 | 0.3459 | 4,147 | 16.12% | Yes | |
| **4** | **0.3467** | **3,723** | **14.47%** | **Yes** | **Yes** |
| 5 | 0.3119 | 3,204 | 12.46% | Yes | |
| 6 | 0.2987 | 2,643 | 10.27% | Yes | |

### Profile Summaries (`student_profiles`, `n = 26,268`)

| Profile | `n` (% Cohort) | Pass Rate | Distinction / Pass / Fail / Wd | Mean Active Days | Median Clicks | Mean Clicks/Day | Median Max Gap | Content % | Forum % | Quiz % |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Cluster 0** | 8,313 (31.65%) | **73.64%** | 19.0% / 54.7% / 15.3% / 11.1% | 39.5 | 743 | 23.6 | 6.0 d | 15.0% | **36.9%** | 7.8% |
| **Cluster 1** | 6,987 (26.60%) | **58.25%** | 9.9% / 48.4% / 26.7% / 15.1% | 23.7 | 386 | 20.7 | 10.0 d | **38.0%** | 11.2% | 8.3% |
| **Cluster 2** | 3,723 (14.17%) | **57.43%** | 9.2% / 48.3% / 28.2% / 14.4% | 19.7 | 331 | 23.4 | 12.0 d | 16.7% | 10.9% | **38.7%** |
| **Cluster 3** | 6,701 (25.51%) | **44.87%** | 6.1% / 38.8% / 36.4% / 18.7% | 16.2 | 160 | 11.2 | 12.0 d | 14.8% | 17.6% | 7.9% |
| *No Activity (0–60d)* | *544 (2.07%)* | ***8.82%*** | *1.3% / 7.5% / 77.9% / 13.2%* | *0.0* | *0* | *0.0* | *—* | *0.0%* | *0.0%* | *0.0%* |

### Course Distribution Audit (Active Clusters)

| Cluster | Modules Present | Presentations Present | `AAA` | `BBB` | `CCC` | `DDD` | `EEE` | `FFF` | `GGG` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Active Cohort Baseline* | *7* | *22* | *2.7%* | *23.4%* | *12.2%* | *19.2%* | *9.5%* | *24.3%* | *8.8%* |
| Cluster 0 | 7 | 22 | 2.6% | 25.8% | 9.0% | 24.6% | 9.5% | 20.5% | 8.0% |
| Cluster 1 | 7 | 22 | 4.1% | 17.8% | 8.8% | 20.7% | 10.9% | 26.9% | 10.7% |
| Cluster 2 | 6 | 20 | 0.0% | 26.2% | 23.9% | 1.2% | 13.3% | 32.4% | 3.0% |
| Cluster 3 | 7 | 22 | 3.0% | 24.6% | 13.3% | 20.7% | 5.8% | 21.8% | 10.9% |

- **Cluster vs. course association:** Small (cluster × module Cramér's $V = 0.168$, cluster × presentation $V = 0.178$). Clusters 0, 1, and 3 span all 22 presentations close to baseline shares. Cluster 2 (quiz-focused) spans 6 modules / 20 presentations because `AAA` offers no quizzes in OULAD and `DDD` has minimal early quiz share.
- **Post-hoc outcome comparison:** Active clusters differ significantly in binary pass rate ($\chi^2 = 1297.23$, $p = 5.9 \times 10^{-281}$, **Cramér's $V = 0.225$**; single-student sensitivity $V = 0.216$; including separate No Activity group $V = 0.266$).

![Q4 Student Profiles](figures/q4_student_profiles.png)

**Answer:** Within-course standardized K-Means selects **$k = 4$** active behavioral profiles (plus the separate 544-student zero-activity group with an 8.8% pass rate): high-frequency forum-engaged learners (`Cluster 0`, 73.6% pass), content-focused learners (`Cluster 1`, 58.3% pass), quiz-focused learners (`Cluster 2`, 57.4% pass), and low-engagement learners (`Cluster 3`, 44.9% pass). Course outcomes differ meaningfully across profiles (Cramér's $V = 0.225$, spanning nearly 29 percentage points among active students).

**Limitations:** **The best Silhouette score is moderate-to-weak (`0.3467`)** and nearly tied with $k = 3$ (`0.3459`), indicating that student behaviors form a continuous spectrum rather than sharply separated clusters. Cluster 2 naturally draws primarily from modules that offer early quizzes (`BBB`, `CCC`, `EEE`, `FFF`).
