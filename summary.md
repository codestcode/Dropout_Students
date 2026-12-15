# Student Dropout Prediction System — Application Concept, Flow & Dashboard Summary

> **Quick Elevator Pitch:** An AI-powered early-warning web platform for universities that predicts which students are at risk of dropping out by the end of their first academic year — enabling academic advisors to intervene early with targeted tutoring, counseling, or financial aid before a student withdraws.

---

## 1. Full Introduction: What Is This Application?

Universities lose a significant percentage of students during or right after their first year, often when warning signs (declining pass rates, failed evaluations, or overdue tuition) were already visible in institutional records. By the time a student formally withdraws, it is too late to help.

The **Student Dropout Prediction System** solves this by combining:
- A modern **Next.js + TypeScript** web dashboard for academic advisors and university administrators.
- A **FastAPI + Python** machine learning backend serving **4 verified AI models** trained on real higher-education data (UCI ML Repository `id=697`, **4,424 students**, **36 original features** expanded into **62 engineered academic & financial indicators**):
  - **LightGBM** *(Primary production model — `89.49%` Test Accuracy, `0.9386` ROC-AUC)*
  - **Weighted Ensemble** *(CatBoost + LightGBM + XGBoost + Logistic Regression — `87.85%` 5-Fold CV Accuracy, `89.27%` Test Accuracy)*
  - **Regularized Tabular MLP (PyTorch Neural Network)** *(`88.59%` Test Accuracy, `0.9368` ROC-AUC)*
  - **Entity-Embedding Tabular ResNet (PyTorch Neural Network)** *(`88.81%` Test Accuracy, `0.9317` ROC-AUC)*

---

## 2. Who Uses It & What Does It Do in General?

### Target Users
- **Academic Advisors:** Identify struggling students early, see why they are at risk, and schedule timely outreach.
- **Department Heads & Deans:** Monitor dropout risk across majors (`Course`), semesters, and cohorts.
- **Financial Aid & Student Support Teams:** Spot students whose primary risk driver is unpaid tuition or debt rather than academics.

### Core Capabilities
1. **Individual Student Risk Prediction:** Enter a student's profile and first-year grades to get an instant dropout probability (`0–100%`), classification (`Dropout` vs. `Not Dropout`), and risk tier (`Low`, `Medium`, `High`).
2. **Multi-Model Comparison:** Switch between **LightGBM**, **Weighted Ensemble**, **PyTorch MLP**, and **PyTorch Tabular ResNet** (or compare all 4 side-by-side) on the same student.
3. **"What-If" Intervention Simulator:** Advisors can adjust key inputs (e.g., *"What if this student clears tuition arrears or passes 2 more courses in Semester 2?"*) and immediately see how the predicted dropout risk drops.
4. **Cohort / Batch Screening:** Upload a CSV of an entire class or semester cohort to rank all students by dropout risk and export a prioritized advisor outreach list.
5. **Actionable Intervention Suggestions:** Translate raw probabilities into clear next steps (academic tutoring vs. financial aid outreach vs. advising check-in).

---

## 3. End-to-End Application Flow

```mermaid
flowchart LR
    A["1. Advisor Opens\nNext.js Dashboard"] --> B["2. Inputs Student Data\n(Single Form or CSV Upload)"]
    B --> C["3. Selects AI Model\n(Default: LightGBM\nor Compare All 4)"]
    C -->|"POST /predict/{model}\n36 JSON Features"| D["4. FastAPI Backend\nValidates Input & Builds\n62 Engineered Features"]
    D --> E["5. Preloaded 5-Fold AI Model\nComputes Dropout Probability"]
    E -->|"JSON Response"| F["6. Dashboard Displays\nRisk Gauge, Risk Drivers &\nRecommended Actions"]
```

### Step-by-Step User Journey
1. **Login / Overview:** The advisor lands on the main dashboard showing cohort-level KPIs and the highest-risk students needing immediate attention.
2. **Select or Enter a Student:** The advisor either clicks a student from the cohort table or opens **New Prediction** to fill in a clean, multi-step form grouped into 4 intuitive sections:
   - *Step 1 — Demographics & Background* (Age, Gender, Marital Status, Nationality, Displaced, Special Needs, Parents' Education/Occupation)
   - *Step 2 — Admissions & Financial Status* (Course/Major, Application Mode & Order, Previous Qualification & Admission Grade, Debtor, Tuition Fees Up to Date, Scholarship Holder)
   - *Step 3 — 1st & 2nd Semester Performance* (Units Credited, Enrolled, Evaluations, Approved, Average Grade, Units Without Evaluations)
   - *Step 4 — Economic Context* (Unemployment Rate, Inflation Rate, GDP — pre-filled with sensible defaults)
3. **Instant AI Inference:** Clicking **Predict Risk** sends a JSON request to FastAPI (`POST /predict/lightgbm` by default). Within milliseconds, the backend runs exact leakage-free feature engineering (`36 → 62` features) and returns the probability and predicted class.
4. **Visual Result & Action Plan:** The UI displays a color-coded risk gauge (`Low < 40%`, `Medium 40–69%`, `High ≥ 70%`), highlights key warning indicators (e.g., overdue tuition, 0 approved units in Semester 2, declining pass rate), and recommends concrete advisor actions.
5. **Compare Models (Optional):** With one click, the advisor (or professor during a live demo) can run the same student through **all 4 models** (`LightGBM`, `Weighted Ensemble`, `PyTorch MLP`, `PyTorch Tabular ResNet`) to verify model agreement.

---

## 4. What the Application Looks Like (Pages & Visual Design)

### Visual Style
- **Clean, Modern Academic SaaS Aesthetic:** Light/dark mode toggle, crisp typography, generous whitespace, and clear semantic risk colors:
  - 🟢 **Green (`Low Risk`):** `< 40%` dropout probability
  - 🟡 **Amber (`Medium Risk`):** `40% – 69%` dropout probability
  - 🔴 **Red (`High Risk`):** `≥ 70%` dropout probability
- **Navigation Layout:** Fixed left sidebar with 5 clean pages:
  1. **Dashboard** (Overview & Analytics)
  2. **Predict Student** (Single-Student Form + Live Risk Gauge + What-If Simulator)
  3. **Batch Screening** (CSV Upload & Risk-Ranked Table)
  4. **Model Performance** (7-Model Benchmarks, ROC Curves, Confusion Matrices)
  5. **About / API Status** (Live `/health` indicator showing all 4 AI models loaded)

---

## 5. Deep Dive: What the Dashboard Should Have, Give, and Do

### A. What the Dashboard Should **Have** (UI Sections & Widgets)
1. **Top KPI Summary Cards (4 Cards):**
   - Total Students Analyzed
   - High-Risk Students Flagged (`count` & `%`)
   - Average Cohort Dropout Risk (`%`)
   - Active Model & Accuracy Badge (e.g., `LightGBM — 89.49% Test Acc | 0.9386 AUC`)
2. **Risk Distribution Donut / Bar Chart:** Visual breakdown of students across `Low`, `Medium`, and `High` risk tiers.
3. **Top Dropout Drivers Panel:** Visual summary of the strongest risk factors observed in the data:
   - Semester 2 approved units & pass rate
   - Semester 1 → Semester 2 grade drop
   - Overdue tuition fees / Debtor status
   - Older age at enrollment / lack of scholarship
4. **Priority At-Risk Students Table:** Searchable, filterable table sorted by highest dropout probability, showing Student ID, Course/Major, Sem 1 & Sem 2 Pass Rate, Tuition Status, Risk Score (`%`), Risk Badge, and a **"View Details / Simulate"** button.
5. **Model Health & Switcher Bar:** Top-right dropdown to select the active AI model (`LightGBM`, `Weighted Ensemble`, `PyTorch MLP`, `PyTorch Tabular ResNet`) plus a live green status dot connected to `GET /health`.

### B. What the Dashboard Should **Give** (Outputs & Insights)
- **Clear Risk Prediction:**
  - `predicted_label`: `"Dropout"` or `"Not Dropout"`
  - `dropout_probability`: Exact percentage (e.g., `84.3%`)
  - `not_dropout_probability`: Complement percentage (e.g., `15.7%`)
  - `risk_level`: `Low`, `Medium`, or `High`
- **Human-Readable Risk Explanation:** Highlighting *why* the student looks risky (e.g., *"Passed 1 of 6 courses in Sem 2 (16.7% pass rate)"* or *"Tuition fees overdue — high financial risk"*).
- **Recommended Intervention Tags:**
  - *Academic Support:* Tutoring / Academic Advising (triggered by low pass rate or Sem 1→2 drop)
  - *Financial Support:* Financial Aid / Payment Plan Outreach (triggered by `Debtor = 1` or `Tuition fees up to date = 0`)
  - *Urgent Advisor Follow-Up:* Immediate 1-on-1 check-in (triggered by `High Risk ≥ 70%`)
- **Multi-Model Agreement Card:** Shows predictions from all 4 models side-by-side so advisors know whether all models agree.

### C. What the Dashboard Should **Do** (Interactive Features)
- **Validate Inputs Automatically:** Friendly form validation matching the backend's 36-feature rules (dropdowns with human-readable labels for `Course`, `Marital Status`, `Application Mode`, toggles for `Debtor`, `Scholarship`, `Tuition Up to Date`).
- **Run Live Predictions via FastAPI:** Call `POST /predict/{model}` seamlessly with loading states and error handling.
- **Simulate Interventions ("What-If" Sliders):** Let advisors tweak Semester 2 approved units, grades, or tuition status and watch the risk gauge update live.
- **Filter & Export:** Filter the cohort table by Risk Tier, Course, or Financial Risk, and export the flagged list as CSV for advising teams.
- **Show Scientific Transparency:** Include a **Model Performance** tab displaying the real evaluation comparison across all 7 trained models (LightGBM, Weighted Ensemble, CatBoost, XGBoost, Logistic Regression, PyTorch MLP, PyTorch Tabular ResNet) with ROC curves and confusion matrices.

---

## 6. Technical Stack Summary

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Frontend** | Next.js (App Router) + TypeScript + Tailwind CSS + Recharts/Chart.js | Interactive advisor dashboard, student form, what-if simulator, charts |
| **Backend API** | FastAPI + Pydantic v2 + Uvicorn | REST API validation, CORS, startup model loading, sub-20ms inference |
| **Traditional ML** | LightGBM, XGBoost, CatBoost, Scikit-learn, Joblib | Highest-accuracy tabular models (`89.49%` LightGBM, `89.27%` Ensemble) |
| **Deep Learning** | PyTorch (`RegularizedTabularMLP` & `EntityEmbeddingTabularResNet`) | Two custom neural network architectures (`88.59%–88.81%` Test Acc) |
| **Verification** | Pytest + 10-Sample Notebook Parity Suite | Guarantees `< 1e-5` prediction match between research notebook and live API |
