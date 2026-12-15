# Problem Statement

## Formulation
Given a student's demographic attributes, socioeconomic indicators, enrollment metadata, financial standing, and first-year academic performance (Semesters 1 & 2), predict whether the student will **drop out** (`1 = Dropout`) or **remain enrolled / graduate** (`0 = Not Dropout`).

## Why Binary Classification Over Original 3-Class?
The raw UCI 697 dataset labels students into three classes: `Graduate` (2,209), `Dropout` (1,421), and `Enrolled` (794).
- In the original 3-class experiments (`drafts/project.ipynb`), `Enrolled` students — who are mid-degree and have not reached a terminal outcome — exhibit substantial feature overlap with both `Graduate` and `Dropout`, capping 3-class accuracy at **78.42%** and `Enrolled` recall at **41%**.
- Reframing the operational task as **Binary Early-Warning Classification (`Dropout = 1` vs. `Not Dropout = 0`)** retains **all 4,424 students** without discarding rows, directly answers the institutional intervention question, and lifts held-out accuracy to **89.49%** (`0.9386` ROC-AUC).

*(An alternative binary formulation excluding `Enrolled` students — confirmed outcomes only, `n = 3,630` — is preserved separately in `drafts/binary_dropout_vs_graduate.ipynb`, where accuracy reaches 93.80%.)*
