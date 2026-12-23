"""Tune the 25-name forest using training CV and validation only."""

from __future__ import annotations

import gc
import hashlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from threadpoolctl import threadpool_limits

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import load_name_dataset
from src.evaluation import classification_metrics
from src.features import hog_feature_matrix

ARTIFACT_PATH = PROJECT_ROOT / "models" / "rf_25_selected.joblib"
REPORT_PATH = PROJECT_ROOT / "reports" / "rf_25_search.json"
BASELINE = {"n_estimators": 200, "max_features": "sqrt", "min_samples_leaf": 2, "class_weight": "balanced_subsample"}
CONFIGS = [
    ("Baseline", BASELINE),
    ("Leaf 1", {**BASELINE, "min_samples_leaf": 1}),
    ("Leaf 1 unweighted", {**BASELINE, "min_samples_leaf": 1, "class_weight": None}),
    ("2% features", {**BASELINE, "max_features": 0.02, "min_samples_leaf": 1}),
    ("4% features", {**BASELINE, "max_features": 0.04, "min_samples_leaf": 1}),
    ("4% features leaf 2", {**BASELINE, "max_features": 0.04}),
    ("7% features", {**BASELINE, "max_features": 0.07, "min_samples_leaf": 1}),
    ("80% bootstrap", {**BASELINE, "min_samples_leaf": 1, "max_samples": 0.8}),
    ("350 trees", {**BASELINE, "n_estimators": 350, "min_samples_leaf": 1}),
]


def data_signature(dataset) -> str:
    """Identify the exact training/validation rows and HOG implementation."""
    digest = hashlib.sha256((PROJECT_ROOT / "src" / "features.py").read_bytes())
    for values in (dataset.train_filenames, dataset.y_train, dataset.validation_filenames, dataset.y_validation):
        for value in values:
            digest.update(str(value).encode("utf-8"))
            digest.update(b"\0")
        digest.update(b"\xff")
    return digest.hexdigest()


def forest(params: dict, *, screening: bool = False) -> RandomForestClassifier:
    settings = {**params, "n_estimators": 80} if screening else params
    return RandomForestClassifier(**settings, random_state=42, n_jobs=4)


def paired_accuracy_interval(truth, baseline, candidate) -> list[float]:
    rng = np.random.default_rng(2519)
    groups = [np.flatnonzero(truth == name) for name in np.unique(truth)]
    difference = (candidate == truth).astype(float) - (baseline == truth).astype(float)
    samples = np.empty(1000)
    for i in range(len(samples)):
        indices = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in groups])
        samples[i] = difference[indices].mean()
    return np.percentile(samples, [2.5, 97.5]).tolist()


def main() -> None:
    print("Loading the 25-name training and validation splits. The test split is excluded.", flush=True)
    dataset = load_name_dataset(
        num_classes=25, train_per_class=900, validation_per_class=200,
        load_test=False, compact_images=True, seed=42,
    )
    signature = data_signature(dataset)
    y_train, y_val, names = dataset.y_train, dataset.y_validation, dataset.class_names
    print("Extracting HOG features...", flush=True)
    x_train = hog_feature_matrix(dataset.x_train, pixels_per_cell=(8, 16))
    x_val = hog_feature_matrix(dataset.x_validation, pixels_per_cell=(8, 16))
    del dataset
    gc.collect()
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    results = []
    with threadpool_limits(limits=4):
        for name, params in CONFIGS:
            print(f"Screening 80-tree, 3-fold CV: {name}", flush=True)
            scores = cross_validate(
                forest(params, screening=True), x_train, y_train, cv=cv, n_jobs=1,
                scoring={"accuracy": "accuracy", "f1": "f1_macro"}, error_score="raise",
            )
            result = {
                "name": name, "parameters": params,
                "screen_cv_accuracy": float(scores["test_accuracy"].mean()),
                "screen_cv_accuracy_std": float(scores["test_accuracy"].std()),
                "screen_cv_macro_f1": float(scores["test_f1"].mean()),
            }
            results.append(result)
            print(f"  CV accuracy {result['screen_cv_accuracy']:.3%}, macro F1 {result['screen_cv_macro_f1']:.3%}", flush=True)

        ranked = sorted(results[1:], key=lambda r: (r["screen_cv_accuracy"], r["screen_cv_macro_f1"]), reverse=True)
        finalists = [results[0], *ranked[:2]]
        baseline_pred = None
        predictions = {}
        for item in finalists:
            print(f"Full-size 3-fold CV: {item['name']}", flush=True)
            scores = cross_validate(
                forest(item["parameters"]), x_train, y_train, cv=cv, n_jobs=1,
                scoring={"accuracy": "accuracy", "f1": "f1_macro"}, error_score="raise",
            )
            item["cv_accuracy"] = float(scores["test_accuracy"].mean())
            item["cv_accuracy_std"] = float(scores["test_accuracy"].std())
            item["cv_macro_f1"] = float(scores["test_f1"].mean())
            print(f"Scoring validation: {item['name']}", flush=True)
            model = forest(item["parameters"]).fit(x_train, y_train)
            pred = model.predict(x_val)
            item["validation_metrics"] = classification_metrics(y_val, pred, names)
            predictions[item["name"]] = pred
            if item["name"] == "Baseline":
                baseline_pred = pred
            print(f"  Validation accuracy {item['validation_metrics']['accuracy']:.3%}", flush=True)
            del model
            gc.collect()

        winner = max(finalists, key=lambda r: (r["validation_metrics"]["accuracy"], r["name"] == "Baseline", r["cv_accuracy"]))
        improved = winner["validation_metrics"]["accuracy"] > results[0]["validation_metrics"]["accuracy"]
        interval = paired_accuracy_interval(y_val, baseline_pred, predictions[winner["name"]])
        print(f"Selected {winner['name']}; fitting the selected forest for the dashboard.", flush=True)
        selected_model = forest(winner["parameters"]).fit(x_train, y_train)

    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "80-tree, 3-fold training-only screen; top two challengers and baseline evaluated at full size with 3-fold CV and validation. Official test not loaded.",
        "class_names": names, "training_images": len(y_train), "validation_images": len(y_val),
        "candidates": results, "selected": winner["name"], "improved_validation": improved,
        "validation_accuracy_change_95pct_paired_interval": interval,
        "generalization_limit": "Validation was used for selection. Writer IDs are unavailable.",
    }
    artifact = {"signature": signature, "improved": improved, "model": selected_model, "selection": winner}
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=ARTIFACT_PATH.parent, suffix=".tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        joblib.dump(artifact, temp_path, compress=1)
        temp_path.replace(ARTIFACT_PATH)
    finally:
        temp_path.unlink(missing_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {REPORT_PATH} and {ARTIFACT_PATH}", flush=True)


if __name__ == "__main__":
    main()
