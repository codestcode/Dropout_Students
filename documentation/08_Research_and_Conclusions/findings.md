# Key Research Findings

1. **First-Year Academic Progress Is the Dominant Signal:** Approved curricular units and pass rates across Semesters 1 and 2, together with semester-to-semester progress and course-relative comparisons, carry the highest predictive importance across all tree models.
2. **Financial Indicators Strongly Separate Outcomes:** Tuition arrears (`Tuition fees up to date == 0`) and debtor status (`Debtor == 1`) strongly elevate dropout probability.
3. **Gradient-Boosted Trees Slightly Lead Deep Learning on 4,424 Rows:** LightGBM (`89.49%` Test Acc, `0.9386` AUC) edged out both PyTorch neural networks (`88.59%`–`88.81%`), consistent with tabular ML literature.
4. **Regularized Tabular MLP Achieves Competitive Probability Ranking:** Its `0.9230` CV ROC-AUC and `0.9368` Test ROC-AUC demonstrate that well-regularized neural networks with engineered features perform within ~0.2% AUC of LightGBM.
