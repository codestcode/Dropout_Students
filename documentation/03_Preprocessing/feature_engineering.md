# Feature Engineering (`AcademicFeatureBuilder`: 36 → 62 Features)

Raw curricular counts (e.g., "passed 4 units") hide relative load and semester-to-semester trajectory. `AcademicFeatureBuilder` adds **26 domain-driven features**:

1. **Pass Rates (3):** `sem1_pass_rate`, `sem2_pass_rate`, `total_pass_rate` (zero-safe division).
2. **Combined Totals (3):** `total_enrolled`, `total_approved`, `total_evaluations`.
3. **Failure & Exam Efficiency (5):** `sem1_failed`, `sem2_failed`, `total_failed`, `sem1_exam_pass_rate`, `sem2_exam_pass_rate`.
4. **Semester 1 → 2 Trajectory (4):** `approved_change`, `pass_rate_change`, `grade_change`, `average_grade`.
5. **Performance Scores & Zero-Activity Flags (5):** `sem1_score`, `sem2_score`, `zero_approved_sem1`, `zero_approved_sem2`, `zero_eval_sem2`.
6. **Financial & Background (3):** `financial_risk` (`Debtor + (1 - Tuition fees up to date)`), `grade_vs_prev_qual`, `age_log` (`log1p(Age)`).
7. **Course-Relative Comparisons (3, stateful — fit on training fold only):** `sem2_approved_vs_course`, `sem2_grade_vs_course`, `total_approved_vs_course` (unseen courses fall back to `overall_averages`).

### Feature Engineering Impact (36 Raw vs. 62 Engineered)
![Feature Engineering Impact](../10_Visualizations/preprocessing/feature_engineering_impact.png)

### Most Important Engineered Features (LightGBM)
![Top Engineered Features](../10_Visualizations/preprocessing/top_engineered_features.png)
