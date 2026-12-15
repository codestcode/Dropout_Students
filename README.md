# Early Student Dropout Prediction System — Graduation Project

An end-to-end **Machine Learning**, **Deep Learning (PyTorch)**, and **FastAPI Production Deployment** graduation project that predicts university student dropout risk by the end of the first academic year.

> **For Professors & Reviewers — Start Here:**
> - **Complete Executable Notebook (All Code, Tables & 30 Embedded Plots):** [`full_projects_notebook.ipynb`](full_projects_notebook.ipynb)
> - **Full 10-Section Academic Documentation & 30 Charts:** [`documentation/README.md`](documentation/README.md)
> - **Complete 7-Model Comparison Report:** [`documentation/06_Model_Evaluation/model_comparison.md`](documentation/06_Model_Evaluation/model_comparison.md)

---

## 1. Project Overview & Problem Formulation

Higher education student dropout carries high academic, personal, and institutional costs. Our system predicts whether a student will **drop out (`1 = Dropout`)** or **remain enrolled / graduate (`0 = Not Dropout`)** using enrollment, demographic, socioeconomic, financial, and Semester 1 & 2 academic records.

- **Dataset:** UCI Machine Learning Repository `id=697` (*Predict Students' Dropout and Academic Success*) — **4,424 students**, **36 original features**, **0 missing values**, **0 duplicates**.
- **Binary Target (All 4,424 Students Preserved):**
  - `0 = Not Dropout` (`Graduate` + `Enrolled`: 3,003 students — 67.88%)
  - `1 = Dropout` (`Dropout`: 1,421 students — 32.12%)
- **Validation & Zero Data Leakage:**
  - Stratified 80/20 Train/Test split (`random_state=42`): **3,539 train** / **885 held-out test**.
  - 5-Fold Stratified Cross-Validation (`random_state=42`).
  - All stateful preprocessing (course-level averages, `OneHotEncoder`, `StandardScaler`, categorical vocabularies) is fitted **strictly inside each training fold**; early stopping monitors **only the validation fold** — the test set is never touched during training.

---

## 2. Feature Engineering (`36 → 62 Features`)

Our custom `AcademicFeatureBuilder` adds **26 domain-driven features** on top of the 36 raw UCI features:
- **Pass Rates & Totals:** `sem1_pass_rate`, `sem2_pass_rate`, `total_pass_rate`, `total_enrolled`, `total_approved`, `total_evaluations`.
- **Failures & Exam Efficiency:** `sem1_failed`, `sem2_failed`, `total_failed`, `sem1_exam_pass_rate`, `sem2_exam_pass_rate`.
- **Semester 1 → 2 Trajectory:** `approved_change`, `pass_rate_change`, `grade_change`, `average_grade`.
- **Performance & Warning Flags:** `sem1_score`, `sem2_score`, `zero_approved_sem1`, `zero_approved_sem2`, `zero_eval_sem2`.
- **Financial Stress & Background:** `financial_risk` (`Debtor + (1 - Tuition fees up to date)`), `grade_vs_prev_qual`, `age_log`.
- **Course-Relative Comparisons (Fold-Scoped):** `sem2_approved_vs_course`, `sem2_grade_vs_course`, `total_approved_vs_course`.

---

## 3. Complete Model Comparison (All 7 Models — Identical Split & Features)

We trained and compared **5 Traditional Machine Learning models** and **2 distinct PyTorch Neural Network architectures** on the exact same 885-student held-out test set:

| Model | Category | 5-Fold CV Acc | 5-Fold CV AUC | Test Acc | Test ROC-AUC | Dropout Prec | Dropout Rec | Dropout F1 | Confusion Matrix `[[TN,FP],[FN,TP]]` | 5-Fold Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** *(Selected Primary)* | Traditional ML | 87.68% | 0.9222 | **89.49%** | **0.9386** | 87.75% | **78.17%** | **0.8268** | `[[570, 31], [62, 222]]` | `2.16s` |
| **Weighted Ensemble** | Traditional ML | **87.85%** | **0.9249** | 89.27% | 0.9382 | 87.65% | 77.46% | 0.8224 | `[[570, 31], [64, 220]]` | `113.60s` |
| **CatBoost** | Traditional ML | 87.65% | 0.9216 | 89.04% | 0.9364 | 87.85% | 76.41% | 0.8173 | `[[571, 30], [67, 217]]` | `95.85s` |
| **XGBoost** | Traditional ML | 87.62% | 0.9222 | 88.93% | 0.9341 | 86.05% | **78.17%** | 0.8192 | `[[565, 36], [62, 222]]` | `14.53s` |
| **Logistic Regression** | Traditional ML | 87.40% | 0.9217 | 89.15% | 0.9339 | **88.52%** | 76.06% | 0.8182 | `[[573, 28], [68, 216]]` | **`1.06s`** |
| **Regularized Tabular MLP** | PyTorch NN | 87.26% | 0.9230 | 88.59% | 0.9368 | 85.88% | 77.11% | 0.8126 | `[[565, 36], [65, 219]]` | `25.75s` |
| **Entity-Embedding Tabular ResNet** | PyTorch NN | 86.97% | 0.9151 | 88.81% | 0.9317 | 86.85% | 76.76% | 0.8150 | `[[568, 33], [66, 218]]` | `44.91s` |

### Key Conclusions
- **Best Overall Model:** **LightGBM** (`89.49%` Test Accuracy, `0.9386` ROC-AUC, `0.8268` Dropout F1, `2.16s` 5-fold training time).
- **Best Cross-Validation Ensemble:** **Weighted Ensemble** (`0.35 CatBoost + 0.25 LightGBM + 0.25 XGBoost + 0.15 LR`) achieved the highest 5-Fold CV Accuracy (`87.85%`) and CV ROC-AUC (`0.9249`).
- **Two Distinct PyTorch Neural Networks:**
  - **Regularized Tabular MLP** (`Linear(128) → BN → ReLU → Dropout(0.30) → Linear(64) → BN → ReLU → Dropout(0.20) → Linear(1)`): achieved `0.9230` CV ROC-AUC (surpassing all 4 individual traditional models on CV AUC) and `0.9368` Test ROC-AUC.
  - **Entity-Embedding Tabular ResNet** (9 learned `nn.Embedding` layers with `<UNK>` handling + 2 Residual Blocks with `SiLU`, `BatchNorm1d`, `Dropout(0.25)`, and `LayerNorm`): achieved `88.81%` Test Accuracy and `0.8150` Dropout F1.

---

## 4. Visual Highlights

### Combined ROC Curves (Traditional ML vs. PyTorch Neural Networks)
![Combined ROC Curve](documentation/10_Visualizations/model_comparison/combined_roc_curve.png)

### Neural Network Architectures
![Neural Network Architectures](documentation/10_Visualizations/neural_networks/nn_architecture_diagrams.png)

### Model Comparison Heatmap & Production Deployment Architecture
![Model Comparison Heatmap](documentation/10_Visualizations/model_comparison/model_comparison_heatmap.png)
![Deployment Architecture](documentation/10_Visualizations/deployment/deployment_architecture.png)

---

## 5. Repository Structure

```text
Dropout_Students/
├── README.md                              # Project overview & defense guide (this file)
├── full_projects_notebook.ipynb           # Complete executable notebook (all 10 sections + 30 plots)
│
├── documentation/                         # Full 10-section academic documentation (36 docs + 30 PNGs)
│   ├── README.md
│   ├── 01_Project_Overview/
│   ├── 02_Dataset_Analysis/
│   ├── 03_Preprocessing/
│   ├── 04_Traditional_Machine_Learning/
│   ├── 05_Neural_Networks/
│   ├── 06_Model_Evaluation/
│   ├── 07_Deployment/
│   ├── 08_Research_and_Conclusions/
│   ├── 09_Experiment_Tracking/
│   └── 10_Visualizations/                 # dataset, preprocessing, traditional_ml, neural_networks, model_comparison, deployment
│
├── traditional_ml_models/                 # Independently exported & verified traditional ML models
│   ├── feature_engineering.py             # Exact 36 -> 62 inference transform
│   ├── export_traditional_models.py       # Reproducible 5-fold exporter
│   ├── verify_all_models.py               # 10/10 parity & edge-case verifier
│   ├── lightgbm/                          # model.joblib, config.json, predict.py, README.md
│   ├── xgboost/                           # model.joblib, config.json, predict.py, README.md
│   ├── catboost/                          # model.joblib, config.json, predict.py, README.md
│   ├── logistic_regression/               # model.joblib, config.json, predict.py, README.md
│   └── ensemble/                          # ensemble_bundle.joblib, config.json, predict.py, README.md
│
├── neural_network_backend/                # Production FastAPI backend (CORS ready for Next.js)
│   ├── main.py                            # /health, /models, /predict/{lightgbm,ensemble,mlp,tabular-resnet}
│   ├── schemas.py                         # Pydantic v2 validation for all 36 raw student features
│   ├── model_loader.py                    # PyTorch classes + startup ModelRegistry
│   ├── services/prediction.py             # Inference feature engineering & 5-fold averaging
│   ├── models/                            # mlp/ & tabular_resnet/ (.pth + preprocessing.joblib)
│   ├── tests/                             # Automated pytest suite (6/6 passing, < 1e-5 parity)
│   └── requirements.txt
│
└── drafts/                                # Preserved historical notebooks (3-class, confirmed binary, etc.)
```

---

## 6. Running the FastAPI Backend & Verification Tests

### Start the Backend Locally
```bash
cd neural_network_backend
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```
- **Interactive Swagger UI:** `http://localhost:8000/docs`
- **Endpoints:**
  - `GET  /health` & `GET /models`
  - `POST /predict/lightgbm` *(Recommended primary model — 89.49% Test Acc)*
  - `POST /predict/ensemble` *(Weighted Ensemble — 87.85% CV Acc)*
  - `POST /predict/mlp` *(PyTorch Regularized Tabular MLP)*
  - `POST /predict/tabular-resnet` *(PyTorch Entity-Embedding Tabular ResNet)*
- **Next.js Integration:** CORS is enabled for `http://localhost:3000` (and configurable via `FRONTEND_ORIGIN`). See [`neural_network_backend/documentation/api_integration.md`](neural_network_backend/documentation/api_integration.md) for the typed TypeScript client.

### Verify All Models & Parity Against the Notebook
```bash
# 1. Verify all 5 exported traditional ML models (10/10 parity < 5e-7 + edge cases)
python traditional_ml_models/verify_all_models.py

# 2. Verify all 4 FastAPI endpoints (health, models, parity < 1e-5, edge cases, 422 validation)
cd neural_network_backend
pytest -v
```
