# Neural Network Architectures & System Design

## 1. Why Neural Networks for Student Dropout Prediction?
While gradient-boosted decision trees (LightGBM, CatBoost, XGBoost) are strong baselines on tabular data, neural networks offer two distinct advantages for an academic graduation project:
1. **Smooth Continuous Representations:** Neural networks learn smooth, differentiable decision boundaries across correlated academic indicators (grades, pass rates, semester-to-semester changes, and financial risk).
2. **Learned Entity Embeddings:** High-cardinality categorical variables (`Course`, `Application mode`, `Mother's/Father's occupation`, `Previous qualification`) can be embedded into dense low-dimensional vector spaces rather than sparse one-hot vectors, capturing semantic similarity between majors or socioeconomic backgrounds.

---

## 2. Shared Input Preprocessing & Feature Engineering (36 → 62 Features)
Both neural networks consume the exact same **36 raw student features** from UCI 697 (`4,424` students, `0` missing values) and apply the identical `AcademicFeatureBuilder` transformation (producing **62 features**):
- **Pass rates (3):** `sem1_pass_rate`, `sem2_pass_rate`, `total_pass_rate`
- **Combined totals (3):** `total_enrolled`, `total_approved`, `total_evaluations`
- **Failed units & exam efficiency (5):** `sem1_failed`, `sem2_failed`, `total_failed`, `sem1_exam_pass_rate`, `sem2_exam_pass_rate`
- **Semester 1 → 2 trajectory (4):** `approved_change`, `pass_rate_change`, `grade_change`, `average_grade`
- **Performance scores & zero-activity warning flags (5):** `sem1_score`, `sem2_score`, `zero_approved_sem1`, `zero_approved_sem2`, `zero_eval_sem2`
- **Financial stress & background (3):** `financial_risk`, `grade_vs_prev_qual`, `age_log`
- **Course-relative comparisons (3, fit strictly on training fold):** `sem2_approved_vs_course`, `sem2_grade_vs_course`, `total_approved_vs_course`

> **Zero Data Leakage:** Course averages, scalers, one-hot encoders, and embedding vocabularies are fitted strictly inside each training fold — never on validation or held-out test data.

---

## 3. Model 1: Regularized Tabular MLP

### Layer-by-Layer Architecture
```mermaid
flowchart TD
    A["62 Engineered Features\n(9 Categoricals + 53 Num/Binary)"] --> B["ColumnTransformer\nOneHotEncoder + StandardScaler"]
    B --> C["Linear(input_dim -> 128)"]
    C --> D["BatchNorm1d(128) -> ReLU -> Dropout(0.30)"]
    D --> E["Linear(128 -> 64)"]
    E --> F["BatchNorm1d(64) -> ReLU -> Dropout(0.20)"]
    F --> G["Linear(64 -> 1) Raw Logit"]
    G --> H["Inference Only: Sigmoid -> P(Dropout)"]
```

| Component | Configuration | Purpose |
| :--- | :--- | :--- |
| Categorical Encoding | `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` | Encodes the 9 nominal ID columns safely for unseen values |
| Numerical/Binary Scaling | `StandardScaler()` | Zero-mean, unit-variance inputs for stable gradient flow |
| Hidden Layer 1 | `Linear(in, 128) -> BatchNorm1d -> ReLU -> Dropout(0.30)` | Extracts non-linear feature interactions with strong regularization |
| Hidden Layer 2 | `Linear(128, 64) -> BatchNorm1d -> ReLU -> Dropout(0.20)` | Compresses learned representation before classification |
| Output Layer | `Linear(64, 1)` | Produces a single raw logit (paired with `BCEWithLogitsLoss`) |
| Optimizer & Scheduler | `AdamW(lr=0.001, weight_decay=0.0001)` + `ReduceLROnPlateau` | Adaptive updates with decoupled L2 regularization |

---

## 4. Model 2: Entity-Embedding Residual Tabular Network (`EntityEmbeddingTabularResNet`)

### Layer-by-Layer Architecture
```mermaid
flowchart TD
    A1["9 Categorical Columns\n(String -> Vocab ID, 0 = UNK)"] --> B1["9 Learned nn.Embedding Layers\ndim = min(16, max(4, (N+1)//2))"]
    A2["53 Numerical & Binary Features"] --> B2["StandardScaler"]
    B1 --> C["Concatenate Embeddings + Scaled Numerics"]
    B2 --> C
    C --> D["Input Projection: Linear(total_dim -> 128)"]
    D --> E["Residual Block 1\nBN -> SiLU -> Dropout(0.25) -> Linear(128)\n-> BN -> SiLU -> Dropout(0.25) -> Linear(128) + Skip"]
    E --> F["Residual Block 2\nBN -> SiLU -> Dropout(0.25) -> Linear(128)\n-> BN -> SiLU -> Dropout(0.25) -> Linear(128) + Skip"]
    F --> G["LayerNorm(128) -> SiLU -> Linear(128 -> 1)"]
    G --> H["Inference Only: Sigmoid -> P(Dropout)"]
```

### How It Differs from the Regularized MLP
1. **Dense Entity Embeddings vs. Sparse One-Hot Encoding:** Instead of creating ~200 sparse binary columns, each categorical column gets a compact learned embedding table. Unseen categories map safely to index `0` (`<UNK>`).
2. **Residual Skip Connections (`x + F(x)`):** Skip connections allow gradients to propagate cleanly through deeper layers and let each block learn refinements on top of the 128-dim projection.
3. **Smooth Activations & Normalization:** Uses `SiLU` (Swish) activations, `LayerNorm` before the output head, stronger decoupled weight decay (`0.001`), and `CosineAnnealingLR` scheduling.

---

## 5. End-to-End Inference Architecture (Next.js ↔ FastAPI ↔ PyTorch)

```mermaid
sequenceDiagram
    participant UI as Next.js Frontend (localhost:3000)
    participant API as FastAPI Backend (localhost:8000)
    participant Svc as services/prediction.py
    participant Reg as ModelRegistry (Startup Loaded)

    UI->>API: POST /predict/mlp or /predict/tabular-resnet (36 JSON fields)
    API->>API: Validate with Pydantic StudentFeaturesRequest
    API->>Svc: Convert to UCI 697 feature dictionary
    Svc->>Reg: Fetch preloaded 5-fold PyTorch models + preprocessing.joblib
    Svc->>Svc: Compute 62 engineered features + fold preprocessing (no refitting)
    Svc->>Svc: Run 5-fold forward pass (eval + no_grad) -> Sigmoid -> Average
    Svc-->>API: Return class, label, probabilities, threshold
    API-->>UI: 200 OK JSON PredictionResponse
```
