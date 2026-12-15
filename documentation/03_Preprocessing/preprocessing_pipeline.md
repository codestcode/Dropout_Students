# Preprocessing Pipeline

## End-to-End Flow
1. **Binary Target Creation:** `y_bin = (y_raw == 'Dropout').astype(int)` (`0 = Not Dropout`, `1 = Dropout`).
2. **Stratified 80/20 Train/Test Split (`random_state=42`):** `3,539` training rows / `885` held-out test rows.
3. **5-Fold Stratified Cross-Validation (`random_state=42`):** Inside each fold, fit `AcademicFeatureBuilder` (36 → 62 features) on the training fold only, then transform train, validation, and test splits.
4. **Model-Specific Feature Formatting:**
   - **LightGBM & XGBoost:** 9 categorical columns cast to `pd.Categorical` with training-fold `known_categories`.
   - **CatBoost:** 9 categorical columns cast to `str` (`cat_features=categorical_cols`).
   - **Logistic Regression & Regularized MLP:** `ColumnTransformer` with `OneHotEncoder(handle_unknown='ignore')` + `StandardScaler()`.
   - **Entity-Embedding Tabular ResNet:** Learned vocabularies (`0 = <UNK>`) for the 9 categoricals + `StandardScaler()` for the 53 numerical/binary features.

![Stratified Split Verification](../10_Visualizations/preprocessing/class_distribution_splits.png)
