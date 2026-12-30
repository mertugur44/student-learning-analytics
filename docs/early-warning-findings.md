# Phase 3 Early-Warning Model Findings (Question 5)

## Key Takeaway

Using only the first **28 days** of behavioral, registration, and early-assessment data (no demographic attributes, no post-day-28 data, trained strictly on 2013 and evaluated once on 2014), the pre-selected **Spark ML Logistic Regression** model achieves **ROC-AUC = 0.730** on the 15,630-registration 2014 test cohort, outperforming both a no-model baseline (0.500) and a single active-days rule (`active_days_28 <= 22`, ROC-AUC = 0.664). At a realistic **top-20% outreach capacity** (3,126 students), **73.0%** of contacted students are truly at risk (73 of 100, vs. 43.6 by chance and 63.7 with the single active-days rule). However, if day-28 assessment scores are excluded as a grading-delay sensitivity check, ROC-AUC drops to **0.695** and F1 to **0.635** (only slightly above the single rule's **0.629**), though top-20% precision remains **71.4%**.

*Reproducible via `src/early_warning.py`, `src/run_phase3.py`, and `tests/test_early_warning.py` (including an automated post-day-28 mutation leakage test). Observational predictive modeling only; does not establish causality.*

---

## 1. Day-28 Enrolled Cohort & Exclusions

Only registrations that were enrolled on day 28 enter the early-warning dataset. Out of **32,593** total registrations in `fact_student_course`, **5,164 (15.84%)** are excluded and **27,429 (84.16%)** are included:

| Cohort Status | Registrations | % of Total | Reason |
|---|---:|---:|---|
| **Included (enrolled on day 28)** | **27,429** | **84.16%** | Active enrollment at day 28 |
| Excluded: `date_unregistration <= 28` | 5,055 | 15.51% | Already withdrawn on or before day 28 (includes 8 source-anomaly rows with `final_result <> 'Withdrawn'`) |
| Excluded: `Withdrawn` with `NULL` unregistration date | 93 | 0.29% | Cannot verify whether withdrawal occurred before or after day 28 |
| Excluded: `date_registration > 28` | 16 | 0.05% | Not yet registered on day 28 (days 32–167; 0 of 16 had VLE clicks `<= 28`) |
| **Total (`fact_student_course`)** | **32,593** | **100.00%** | |

*(Note: 7 included registrations have `date_registration IS NULL`; they are retained and imputed using the 2013 training median inside the Spark ML pipeline.)*

---

## 2. Temporal Split (2013 Train → 2014 Test) & Overlap Audit

Target: `at_risk = 1` when `final_result IN ('Fail', 'Withdrawn')`, `0` when `final_result IN ('Pass', 'Distinction')`.

| Split / Presentation | Registrations | Unique Students | At-Risk (`Fail` + `Withdrawn`) | At-Risk Rate | Modules Present |
|---|---:|---:|---:|---:|---|
| **Train: 2013 Total** | **11,799** | **11,679** | **5,233** | **44.35%** | `AAA, BBB, DDD, EEE, FFF, GGG` (6) |
| — `2013B` | 4,121 | — | 2,028 | 49.21% | `BBB, DDD, FFF` (3) |
| — `2013J` | 7,678 | — | 3,205 | 41.74% | `AAA, BBB, DDD, EEE, FFF, GGG` (6) |
| **Test: 2014 Total** | **15,630** | **14,445** | **6,817** | **43.61%** | `AAA, BBB, CCC, DDD, EEE, FFF, GGG` (7) |
| — `2014B` | 6,506 | — | 3,149 | 48.40% | `BBB, CCC, DDD, EEE, FFF, GGG` (6) |
| — `2014J` | 9,124 | — | 3,668 | 40.20% | `AAA, BBB, CCC, DDD, EEE, FFF, GGG` (7) |
| — *Seen 6 Modules (in 2013)* | 12,141 | — | 5,006 | 41.23% | `AAA, BBB, DDD, EEE, FFF, GGG` |
| — *Unseen Module (`CCC`, 2014 only)* | 3,489 | — | 1,811 | 51.91% | `CCC` (`2014B`: 1,498; `2014J`: 1,991) |

- **Student overlap across years:** **1,369** unique students appear in both 2013 train and 2014 test (**1,450** test rows, **9.28%** of 2014 test; at-risk rate **60.55%**). Results are reported separately for returning vs. new students below.
- **Unseen module in 2014:** Module **`CCC`** did not exist in 2013 at all (3,489 test rows, **22.32%** of test). Because `code_module` is excluded from model features, predictions on `CCC` rely purely on generalizable behavioral and early-assessment signals.
- **Calendar overlap limitation (`2013J` vs. `2014B`):** In OULAD, `B` presentations start in February and `J` presentations start in October (`2013J` runs 261–268 days, ending roughly June–July 2014). Therefore, `2014B` (February 2014) starts **before `2013J` finishes** and before `2013J` final outcomes would be available in live deployment. `2014J` (October 2014) is strictly prospective after `2013J` concludes. For transparency, `2014B` and `2014J` are evaluated and reported separately.

---

## 3. Feature Engineering, Day-28 Availability & Selection (2013 Only)

Full-term columns from `fact_student_course` and 60-day clusters from `student_profiles` are **never used**. Every feature is recomputed from clean tables and `fact_daily_activity` restricted strictly to `date <= 28` and `date_submitted <= 28`.

### Final 14 Features Kept (Selected on 2013 Data Only)

From 15 low-redundancy candidates, greedy priority-order Spearman filtering on 2013 (`|rho| >= 0.70`) dropped 1 feature (`distinct_activity_types_28`, Spearman $\rho = 0.743$ with `active_days_28`), leaving **14 features**:

| # | Feature | Source & Day-28 Filter | Truly Known on Day 28? | Standardized LR Coef (2013) |
|---:|---|---|---|---:|
| 1 | `missed_due_assessment_28` | Non-Exam `due_date <= 28` with no submission (or banked) `<= 28` | Yes — missingness is certain at end of day 28 | +0.612 |
| 2 | `mean_score_28` | Mean score of non-banked `date_submitted <= 28` (2013 median imputed inside pipeline) | **Assumption:** submitted `<= 28`, but OULAD lacks `date_graded` (sensitivity tested without it) | -0.548 |
| 3 | `active_days_28` | Distinct VLE days (`date <= 28`, pre-course days included) | Yes | -0.308 |
| 4 | `days_since_last_activity_28` | `28 - last_active_day_28` (capped at `56` if no VLE activity) | Yes | +0.229 |
| 5 | `studied_credits` | `student_info` | Yes (at registration) | +0.157 |
| 6 | `num_of_prev_attempts` | `student_info` | Yes (at registration) | +0.138 |
| 7 | `is_february_presentation` | `code_presentation` ends with `B` (1/0) | Yes (day 0) | +0.136 |
| 8 | `share_forumng_28` | `clicks_forumng_28 / total_clicks_28` (0 if no clicks) | Yes | -0.135 |
| 9 | `has_banked_assessment_28` | `is_banked = 1 AND date_submitted <= 28` (1/0) | Yes (transferred at course start, day `-1`) | +0.093 |
| 10 | `log_clicks_per_active_day_28` | `log1p(total_clicks_28 / active_days_28)` (0 if no activity) | Yes | +0.085 |
| 11 | `submitted_assessments_28` | Count of non-banked submissions with `date_submitted <= 28` | Yes | +0.028 |
| 12 | `share_oucontent_28` | `clicks_oucontent_28 / total_clicks_28` (0 if no clicks) | Yes | +0.015 |
| 13 | `share_quiz_28` | `clicks_quiz_28 / total_clicks_28` (0 if no clicks) | Yes | +0.007 |
| 14 | `date_registration` | `student_registration` (`<= 28`; 2013 median imputed for 7 `NULL`s) | Yes | -0.001 |

### Excluded Features and Reasons

| Excluded Feature(s) | Reason for Exclusion |
|---|---|
| `final_result`, `date_unregistration`, post-day-28 VLE/assessments | Future outcome / target leakage. |
| `fact_student_course` full-term VLE & first-assessment columns; `student_profiles` (60d) | Computed without a 28-day cutoff (leakage). |
| `gender`, `disability`, `region`, `imd_band`, `highest_education`, `age_band` | Personal/protected demographic attributes excluded per project policy. |
| `code_module` | Module `CCC` never appears in 2013; excluding module ID forces generalization across courses. |
| `distinct_activity_types_28` | Dropped by 2013 correlation filter (Spearman $\rho = 0.743$ with `active_days_28`). |
| `late_submissions_28` | Excluded because `DDD 2013B` (and `CCC 2014B/J`) record 100% post-due timestamps on their first `CMA` (Phase 2 recording artifact); `missed_due_assessment_28` captures missed deadlines cleanly. |
| `active_days_w1_2`, `active_days_w3_4`, `active_days_pre_course`, `activity_trend`, `log_total_clicks_28`, `log_clicks_w3_4` | Sums, differences, or products of kept features (`active_days_28`, `log_clicks_per_active_day_28`). |
| `has_any_vle_activity_28`, `has_submitted_assessment_28`, `has_score_28`, `date_registration_missing` | Redundant indicator flags derived directly from kept counts/values (or affecting only 7 rows). |
| `max_inactivity_gap_28`, `module_presentation_length`, `has_assessment_due_by_28` | Redundant with recency/frequency or act as indirect course-module proxies. |

---

## 4. Model Selection, Thresholding & Risk Tiers (2013 Only)

All preprocessing (`Imputer` medians, `StandardScaler`), model selection, F1 decision thresholds, and risk-tier cutoffs were fitted **strictly on the 2013 training set** using **5-fold student-grouped cross-validation** (`pmod(xxhash64(id_student), 5)`). The 2014 test set was scored **once**.

- **Pre-specified model selection rule:** Select `GBTClassifier` (`maxDepth=4, maxIter=40, stepSize=0.1, seed=42`) only if its 2013 5-fold CV ROC-AUC exceeds `LogisticRegression` (`regParam=0.01, maxIter=100`) by at least **+0.010**; otherwise select the simpler Logistic Regression.
  - 2013 CV ROC-AUC — **Logistic Regression:** **0.7592** (folds: `0.7638, 0.7547, 0.7417, 0.7743, 0.7617`)
  - 2013 CV ROC-AUC — **GBTClassifier:** **0.7651** (folds: `0.7789, 0.7579, 0.7483, 0.7756, 0.7650`)
  - Difference: `+0.0059 < 0.010` → **Selected model: Logistic Regression**.
  - 2013 CV ROC-AUC — **Logistic Regression (no score sensitivity):** **0.7169** (`-0.0423` vs. full model).
- **Decision thresholds (2013 OOF F1 maximization):**
  - Single rule: `active_days_28 <= 22` (2013 train F1 = `0.6314`)
  - Logistic Regression: `p >= 0.3554` (2013 OOF F1 = `0.6679`)
  - GBTClassifier: `p >= 0.3028` (2013 OOF F1 = `0.6747`)
  - Logistic Regression (no score): `p >= 0.3188` (2013 OOF F1 = `0.6482`)
- **Power BI risk-tier cutoffs (2013 OOF quantiles of selected model):**
  - `Low`: $p < 0.3900$ (bottom 50% in 2013)
  - `Medium`: $0.3900 \le p < 0.6295$ (50th–80th percentile in 2013)
  - `High`: $p \ge 0.6295$ (top 20% in 2013; yields 3,889 rows / 24.9% on 2014 test, where 72.1% are truly at risk).

---

## 5. Single Evaluation on 2014 Test Set (`n = 15,630`, Base Rate = 43.61%)

### Overall Method Comparison (`2014 Total`)

| Method | ROC-AUC | PR-AUC | F1 | Precision | Recall | Alert Rate | Top-20% Precision (`n=3,126`) | Plain-Language Summary (F1 Threshold / Top-20%) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline (All At-Risk) | 0.500 | 0.436 | 0.607 | 43.6% | 100.0% | 100.0% | 43.6% | Catches 100/100 at-risk, but only 44/100 alerts are truly at risk (top 20%: 44/100) |
| Single Rule (`active_days_28 <= 22`) | 0.664 | 0.594 | 0.629 | 48.5% | 89.1% | 80.1% | 63.7% | Catches 89/100 at-risk; 49/100 alerts are truly at risk; top 20%: **64/100** |
| **Logistic Regression *(selected)*** | **0.730** | **0.635** | **0.659** | **57.3%** | **77.5%** | **58.9%** | **73.0%** | **Catches 78/100 at-risk; 57/100 alerts are truly at risk; top 20%: 73/100** |
| GBTClassifier *(not selected)* | 0.738 | 0.701 | 0.657 | 53.1% | 86.1% | 70.7% | 74.3% | Catches 86/100 at-risk; 53/100 alerts are truly at risk; top 20%: 74/100 |
| Selected Model (No Score) | 0.695 | 0.666 | 0.635 | 49.9% | 87.3% | 76.2% | 71.4% | Catches 87/100 at-risk; 50/100 alerts are truly at risk; top 20%: **71/100** |

*(Note: Selected Logistic Regression confusion matrix on 2014 Total: `TP = 5,283`, `FP = 3,930`, `FN = 1,534`, `TN = 4,883`. Evaluating top-20% separately within each presentation — `2014B` `n=1,302` + `2014J` `n=1,825` = `3,127` rows — yields **73.33%** truly at risk. A majority-class baseline predicting everyone as not-at-risk gets 0% recall and F1 = 0.000.)*

![Q5 Early Warning Model Comparison](figures/q5_early_warning.png)

### Honest Assessment vs. Simple Rule & No-Score Sensitivity

- **Is the model meaningfully better than the single active-days rule?** **Yes on ranking and targeted outreach, with a clear caveat on day-28 grades:**
  - With day-28 assessment scores included, Logistic Regression beats `active_days_28 <= 22` by **+0.066 ROC-AUC** (`0.730` vs. `0.664`), **+9.3 pp top-20% precision** (`73.0%` vs. `63.7%`, i.e., 73 vs. 64 truly at-risk per 100 contacted), and **+0.031 F1** (`0.659` vs. `0.629`) while cutting alert volume from **80.1%** down to **58.9%** of the class.
  - **Without `mean_score_28`** (if tutor-marked TMA grades are not yet available on day 28), ROC-AUC drops by **-0.036** to **`0.695`** (only `+0.031` above the single active-days rule) and F1 drops to **`0.635`** (nearly identical to the single rule's `0.629`). Even without scores, however, top-20% precision stays **71.4%** vs. **63.7%** (`+7.7 pp`), because `missed_due_assessment_28` and `days_since_last_activity_28` still rank the most urgent quintile well.
  - The pre-specified parsimony rule held up well on 2014: GBT's test ROC-AUC advantage over Logistic Regression was only `+0.008` (`0.738` vs. `0.730`) and its F1 was slightly lower (`0.657` vs. `0.659`).

### Subgroup Breakdown for the Selected Model (Logistic Regression)

| 2014 Test Slice | `n` | Base Rate | ROC-AUC | F1 | Precision (of 100 alerts) | Recall (of 100 at-risk) | Top-20% Truly At-Risk (of 100) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **2014 Total** | **15,630** | **43.6%** | **0.730** | **0.659** | **57.3%** (57) | **77.5%** (78) | **73.0%** (73) |
| **`2014B`** *(overlaps `2013J`)* | 6,506 | 48.4% | 0.765 | 0.699 | 58.4% (58) | 87.1% (87) | **86.3%** (86) |
| **`2014J`** *(strictly prospective)* | 9,124 | 40.2% | 0.708 | 0.621 | 56.3% (56) | 69.2% (69) | **64.1%** (64) |
| **Seen 6 Modules** | 12,141 | 41.2% | 0.707 | 0.628 | 53.6% (54) | 75.9% (76) | **67.8%** (68) |
| **Unseen Module (`CCC`)** | 3,489 | 51.9% | **0.804** | **0.755** | **69.9%** (70) | **82.0%** (82) | **90.3%** (90) |
| *Returning Students (in 2013 & 2014)* | 1,450 | 60.6% | 0.764 | 0.793 | 71.3% (71) | 89.3% (89) | 87.2% (87) |
| *New Students Only* | 14,180 | 41.9% | 0.721 | 0.640 | 55.4% (55) | 75.8% (76) | 70.9% (71) |

- **2014B vs. 2014J:** Performance is noticeably lower on the strictly prospective `2014J` cohort (`0.708` AUC, `64.1%` top-20% precision) than on `2014B` (`0.765` AUC, `86.3%` top-20% precision), reflecting both lower base risk (40.2% vs. 48.4%) and term-level shift (the fixed `0.355` threshold alerts 49.5% of `2014J` vs. 72.2% of `2014B`).
- **Unseen module (`CCC`):** Generalization to `CCC` is strong (`0.804` AUC, `90.3%` top-20% precision), aided by `CCC` scheduling its first `CMA` on day 18 so early submission and score signals are available for 88% of `CCC` students by day 28.
- **Returning students:** Excluding the 1,450 returning-student rows leaves performance nearly intact on the 14,180 completely new student registrations (`0.721` AUC, `70.9%` top-20% precision).

---

## 6. Limitations

1. **Assessment grading delay assumption:** OULAD provides `date_submitted` but no `date_graded`. Using `mean_score_28` assumes submissions made on or before day 28 are already graded by day 28; removing `mean_score_28` reduces 2014 ROC-AUC from `0.730` to `0.695`.
2. **Calendar overlap (`2013J` vs. `2014B`):** `2014B` starts ~4 months before `2013J` finishes, so in live production `2013J` final labels would not yet exist on day 28 of `2014B`. The `2014J` slice (`0.708` AUC) is the realistic prospective estimate.
3. **Course schedule heterogeneity:** `EEE` (first due day 33) and `GGG` (day 61) have no assessments due by day 28, so early-assessment signals are unavailable for those courses.
4. **False-alarm rate at the F1 threshold:** At `p >= 0.355`, 43 of 100 flagged students eventually pass (`FP = 3,930`). In practice, ranking students and prioritizing the highest-risk 20% (`73.0%` truly at risk) is far more actionable for limited advisor capacity.
5. **Observational prediction only:** Model coefficients reflect predictive associations, not causal levers for intervention.

---

## 7. Post-hoc Error Analysis

*Diagnostic inspection performed after the single 2014 evaluation to explain why the selected Logistic Regression model achieved higher **ROC-AUC** (`0.730` vs. `0.695`) but lower **PR-AUC** (`0.635` vs. `0.666`) than the no-score sensitivity model. No features, models, thresholds, or reported test metrics were changed.*

### Finding: Top-of-Ranking Precision Collapse Driven by a `weight = 0` Scoring-Scale Shift in `BBB 2014J`

PR-AUC weights precision at the very top of the risk ranking (low recall) far more heavily than ROC-AUC. Comparing top-percentile precision reveals a sharp inversion at the top 1%–10% of predicted probabilities:

| Top Risk Slice (`2014 Total`, `n = 15,630`) | Full LR Precision (FP) | No-Score LR Precision (FP) | Full LR FP from `BBB 2014J` | Full LR Precision in `BBB 2014J` vs. Other 12 Courses |
|---|---:|---:|---:|---|
| **Top 1%** (`n = 157`) | **66.2%** (53) | **97.5%** (4) | **53 / 53 (100.0%)** | `48.5%` (`n=103`) vs. `100.0%` (`n=54`, 0 FP) |
| **Top 5%** (`n = 782`) | **59.1%** (320) | **93.0%** (55) | **315 / 320 (98.4%)** | `39.3%` (`n=519`) vs. `98.1%` (`n=263`, 5 FP) |
| **Top 10%** (`n = 1,563`) | **68.0%** (500) | **86.1%** (217) | **448 / 500 (89.6%)** | `39.1%` (`n=736`) vs. `93.7%` (`n=827`, 52 FP) |
| **Top 20%** (`n = 3,126`) | **73.0%** (845) | **71.4%** (893) | — | Full LR recovers above No-Score LR |

### Root Cause (`assessments.weight = 0` and `mean_score_28` vs. `missed_due_assessment_28`)

1. **Only one assessment due `<= 28` has `weight = 0` across all 22 presentations:** **`BBB 2014J`, `id_assessment = 15020` (`TMA`, `due_date = 19`, `weight = 0.0`)**. All 8 assessments due `<= 28` in the 2013 training set had `weight > 0` (`2.0` to `12.5`) and standard `0–100` grading (mean `74.6`, SD `14.3`).
2. **`missed_due_assessment_28` is NOT the cause:** In `BBB 2014J`, only **5.5%** (`98 / 1,773`) missed TMA `15020` by day 28, and their pass rate is **11.2%** (88.8% at-risk), consistent with other weighted presentations (`BBB 2013B`: 5.8%, `BBB 2013J`: 12.0%, `BBB 2014B`: 5.6%).
3. **`mean_score_28` IS the proven cause:** Across all 1,776 raw submissions for `BBB 2014J` TMA `15020`, scores are almost exclusively **`100`** (`n = 1,022`, pass rate **66.8%**) or **`1`** (`n = 717`, pass rate **62.1%**) — plus 15 zeros (60.0% pass) and 22 other values — indicating a binary/formative coding shift rather than a `0–100` percentage grade. Within the `BBB 2014J` day-28 cohort (`n = 1,773`, overall pass rate **64.9%**), the **688** students with `mean_score_28 < 40` pass at **65.7%** (vs. 0%–16.7% in `BBB 2013B/2013J/2014B`).
4. **Mechanism:** Logistic Regression linearly extrapolates its standardized score coefficient (`-0.548`) down to `score = 1` (~5.1 SD below the 2013 training mean), assigning `risk_probability = 0.90–0.986` to hundreds of normal passing-track `BBB 2014J` students and placing them above genuinely at-risk non-submitters. (Tree-based `GBTClassifier` is less sensitive because leaf values saturate below the lowest 2013 split, explaining its higher 2014 PR-AUC of `0.701`.)
5. **Diagnostic confirmation (not a replacement for reported 2014 test metrics):**
   - On `BBB 2014J` alone (`n = 1,773`): Full LR drops to ROC-AUC `0.585` / PR-AUC `0.409` vs. No-Score LR `0.665` / `0.562`.
   - Across the other 12 test presentations (`n = 13,857`, excluding `BBB 2014J`): Full LR clearly beats No-Score LR on **both** ROC-AUC (`0.764` vs. `0.706`) and **PR-AUC (`0.744` vs. `0.682`, +0.061)**. This single presentation also accounts for much of the apparent gap between `2014B` (`0.765` AUC) and `2014J` (`0.708` AUC).

### Future Work (Not Applied to Preserve 2014 Test Integrity)

- Compute `mean_score_28` only over graded assessments with `weight > 0` (while keeping `missed_due_assessment_28` for all scheduled deadlines, since non-submission remains strongly predictive even at `weight = 0`).
- Add a pre-scoring input-drift guard that flags any assessment whose score distribution deviates from the historical `0–100` scale (for example, bimodal `{1, 100}` coding) and falls back to the no-score model or skips score contribution for that assessment.
- Cap/Winsorize standardized continuous inputs in linear models so extreme out-of-distribution values cannot dominate top-percentile rankings.
