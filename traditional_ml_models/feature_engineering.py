"""Inference-time feature engineering matching AcademicFeatureBuilder from binary_dropout_vs_not_dropout.ipynb."""

import numpy as np
import pandas as pd


def build_engineered_features(
    df: pd.DataFrame,
    course_averages: pd.DataFrame,
    overall_averages: pd.Series,
) -> pd.DataFrame:
    """Apply the exact 36 -> 62 feature engineering transform without refitting."""
    data = df.copy()

    enr1 = data["Curricular units 1st sem (enrolled)"]
    app1 = data["Curricular units 1st sem (approved)"]
    evl1 = data["Curricular units 1st sem (evaluations)"]
    grd1 = data["Curricular units 1st sem (grade)"]

    enr2 = data["Curricular units 2nd sem (enrolled)"]
    app2 = data["Curricular units 2nd sem (approved)"]
    evl2 = data["Curricular units 2nd sem (evaluations)"]
    grd2 = data["Curricular units 2nd sem (grade)"]

    # 1. Pass rates
    data["sem1_pass_rate"] = np.where(enr1 > 0, app1 / enr1, 0.0)
    data["sem2_pass_rate"] = np.where(enr2 > 0, app2 / enr2, 0.0)

    # 2. Combined totals
    data["total_enrolled"] = enr1 + enr2
    data["total_approved"] = app1 + app2
    data["total_evaluations"] = evl1 + evl2
    data["total_pass_rate"] = np.where(
        data["total_enrolled"] > 0,
        data["total_approved"] / data["total_enrolled"],
        0.0,
    )

    # 3. Failed courses & exam efficiency
    data["sem1_failed"] = enr1 - app1
    data["sem2_failed"] = enr2 - app2
    data["total_failed"] = data["sem1_failed"] + data["sem2_failed"]
    data["sem1_exam_pass_rate"] = np.where(evl1 > 0, app1 / evl1, 0.0)
    data["sem2_exam_pass_rate"] = np.where(evl2 > 0, app2 / evl2, 0.0)

    # 4. Semester 1 -> 2 trajectory
    data["approved_change"] = app2 - app1
    data["pass_rate_change"] = data["sem2_pass_rate"] - data["sem1_pass_rate"]
    data["grade_change"] = grd2 - grd1
    data["average_grade"] = (grd1 + grd2) / 2.0

    # 5. Performance scores & zero-activity warning flags
    data["sem1_score"] = app1 * grd1
    data["sem2_score"] = app2 * grd2
    data["zero_approved_sem1"] = (app1 == 0).astype(int)
    data["zero_approved_sem2"] = (app2 == 0).astype(int)
    data["zero_eval_sem2"] = (evl2 == 0).astype(int)

    # 6. Financial risk & student background
    data["financial_risk"] = data["Debtor"] + (1 - data["Tuition fees up to date"])
    data["grade_vs_prev_qual"] = data["Admission grade"] - data["Previous qualification (grade)"]
    data["age_log"] = np.log1p(data["Age at enrollment"])

    # 7. Course-relative performance (fallback to overall_averages for unseen Courses)
    course_info = data[["Course"]].join(course_averages, on="Course").fillna(overall_averages)
    data["sem2_approved_vs_course"] = app2 - course_info["avg_sem2_approved"]
    data["sem2_grade_vs_course"] = grd2 - course_info["avg_sem2_grade"]
    data["total_approved_vs_course"] = data["total_approved"] - course_info["avg_total_approved"]

    return data


def normalize_cat_series(series: pd.Series) -> pd.Series:
    """Convert categorical IDs to clean strings (e.g. 9238.0 -> '9238') to prevent float-upcast mismatches."""
    def _fmt(v):
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            return str(int(v))
        return str(v)
    return series.map(_fmt)

