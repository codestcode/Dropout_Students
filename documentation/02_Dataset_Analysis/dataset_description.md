# Dataset Description

- **Name:** Predict Students' Dropout and Academic Success
- **Source:** UCI Machine Learning Repository (`id=697`), fetched programmatically via `ucimlrepo.fetch_ucirepo(id=697)`.
- **Instances:** **4,424** individual undergraduate students across multiple degree programs.
- **Raw Features:** **36** columns spanning four domains:
  1. **Demographics & Background (9):** `Marital Status`, `Nacionality`, `Gender`, `Age at enrollment`, `Displaced`, `International`, `Educational special needs`, `Mother's/Father's qualification & occupation`.
  2. **Enrollment & Admissions (6):** `Application mode`, `Application order`, `Course`, `Daytime/evening attendance`, `Previous qualification`, `Previous qualification (grade)`, `Admission grade`.
  3. **Financial Indicators (3):** `Debtor`, `Tuition fees up to date`, `Scholarship holder`.
  4. **Academic Performance — Semesters 1 & 2 (12):** Credited, enrolled, evaluations, approved, average grade, and units without evaluations for both semesters.
  5. **Macroeconomic Context (3):** `Unemployment rate`, `Inflation rate`, `GDP`.

![Target Distribution](../10_Visualizations/dataset/target_distribution.png)
