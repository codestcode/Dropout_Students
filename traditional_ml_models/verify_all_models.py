"""Independent verification script for all 5 exported traditional ML models."""

import importlib.util
import json
import math
import pathlib
import sys

BASE = pathlib.Path(__file__).resolve().parent
TOLERANCE = 1e-6


def load_predict_module(folder_name: str):
    path = BASE / folder_name / "predict.py"
    spec = importlib.util.spec_from_file_location(f"trad_{folder_name}_predict", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    parity_path = BASE / "parity_samples.json"
    samples = json.loads(parity_path.read_text(encoding="utf-8"))
    assert len(samples) == 10, f"Expected 10 parity samples, got {len(samples)}"

    for name in ["lightgbm", "xgboost", "catboost", "logistic_regression", "ensemble"]:
        mod = load_predict_module(name)
        bundle = mod.load_bundle()
        assert len(bundle["raw_feature_names"]) == 36
        assert bundle["target_mapping"] == {0: "Not Dropout", 1: "Dropout"}
        assert bundle["threshold"] == 0.5

        max_diff = 0.0
        for s in samples:
            res = mod.predict_single(s["features"], bundle)
            exp = s["expected"][name]
            prob = res["dropout_probability"]
            assert math.isfinite(prob) and 0.0 <= prob <= 1.0
            diff = abs(prob - exp["dropout_probability"])
            max_diff = max(max_diff, diff)
            assert diff < TOLERANCE, f"{name} sample {s['index']} diff={diff}"
            assert res["predicted_class"] == exp["predicted_class"], f"{name} class mismatch"
            assert res["predicted_label"] == ("Dropout" if res["predicted_class"] == 1 else "Not Dropout")

        # Edge case: 0 enrolled/evaluated units + unseen categorical codes
        edge = dict(samples[0]["features"])
        edge["Curricular units 1st sem (enrolled)"] = 0
        edge["Curricular units 1st sem (evaluations)"] = 0
        edge["Curricular units 1st sem (approved)"] = 0
        edge["Curricular units 1st sem (grade)"] = 0.0
        edge["Curricular units 2nd sem (enrolled)"] = 0
        edge["Curricular units 2nd sem (evaluations)"] = 0
        edge["Curricular units 2nd sem (approved)"] = 0
        edge["Curricular units 2nd sem (grade)"] = 0.0
        edge["Course"] = 999999
        edge["Application mode"] = 9999
        edge_res = mod.predict_single(edge, bundle)
        assert math.isfinite(edge_res["dropout_probability"])
        assert 0.0 <= edge_res["dropout_probability"] <= 1.0

        sample0 = mod.predict_single(samples[0]["features"], bundle)
        print(
            f"[PASS] {name:20s} | 10/10 parity ok (max_diff={max_diff:.2e}) | "
            f"sample0_prob={sample0['dropout_probability']:.6f} ({sample0['predicted_label']}) | edge_ok=True"
        )

    print("\nALL 5 TRADITIONAL ML MODELS VERIFIED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
