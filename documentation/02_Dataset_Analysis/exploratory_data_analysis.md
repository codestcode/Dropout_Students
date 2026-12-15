# Exploratory Data Analysis (EDA)

## Key Observations
1. **Academic Performance Dominates Dropout Signal:** Students who drop out approve dramatically fewer courses in both Semester 1 and Semester 2 and show sharp drops in Semester 2 grades (often falling to `0.0`).
2. **Financial Stress Is a Major Predictor:** Overdue tuition fees (`Tuition fees up to date == 0`) and `Debtor == 1` are strongly associated with dropout, whereas `Scholarship holder == 1` strongly correlates with retention.
3. **Age at Enrollment:** Older students at enrollment exhibit a noticeably higher dropout rate than traditional-age entrants (`18–20`).

### Numerical Feature Distributions
![Numerical Distributions](../10_Visualizations/dataset/numerical_distributions.png)

### Categorical & Binary Feature Relationships
![Categorical Distributions](../10_Visualizations/dataset/categorical_distributions.png)

### Correlation Heatmap
![Correlation Heatmap](../10_Visualizations/dataset/correlation_heatmap.png)

### Feature vs. Target Relationships
![Feature Target Relationships](../10_Visualizations/dataset/feature_target_relationships.png)
