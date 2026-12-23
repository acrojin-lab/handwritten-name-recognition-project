"""Compare spatial features with the 25-name HOG baseline on validation."""

from __future__ import annotations

import gc
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.model_selection import StratifiedKFold, cross_validate
from threadpoolctl import threadpool_limits

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.rf_25_features import combine_features, spatial_features, spatial_signature
from experiments.rf_25_search import ARTIFACT_PATH as BASE_ARTIFACT, REPORT_PATH as BASE_REPORT, BASELINE, forest
from src.dataset import load_name_dataset
from src.evaluation import classification_metrics
from src.features import hog_feature_matrix

ARTIFACT_PATH = PROJECT_ROOT / "models" / "rf_25_spatial_selected.joblib"
REPORT_PATH = PROJECT_ROOT / "reports" / "rf_25_feature_search.json"


def main() -> None:
    print("Loading training and validation images only...", flush=True)
    dataset = load_name_dataset(num_classes=25, train_per_class=900, validation_per_class=200,
                                load_test=False, compact_images=True, seed=42)
    signature = spatial_signature(dataset)
    y_train, y_val, names = dataset.y_train, dataset.y_validation, dataset.class_names
    print("Extracting HOG and spatial ink features...", flush=True)
    train_hog = hog_feature_matrix(dataset.x_train, pixels_per_cell=(8, 16))
    val_hog = hog_feature_matrix(dataset.x_validation, pixels_per_cell=(8, 16))
    train_spatial = spatial_features(dataset.x_train, "zones_profiles")
    val_spatial = spatial_features(dataset.x_validation, "zones_profiles")
    from experiments.rf_25_search import data_signature
    baseline_signature = data_signature(dataset)
    del dataset
    gc.collect()

    baseline_artifact = joblib.load(BASE_ARTIFACT)
    if baseline_artifact["signature"] != baseline_signature or baseline_artifact["selection"]["name"] != "Baseline":
        raise ValueError("The saved baseline does not match the current data or baseline settings.")
    baseline_pred = baseline_artifact["model"].predict(val_hog)
    baseline_metrics = classification_metrics(y_val, baseline_pred, names)
    baseline_selection = baseline_artifact["selection"]
    del baseline_artifact
    gc.collect()

    results = [{"name": "HOG baseline", "recipe": "hog", "cv_accuracy": baseline_selection["cv_accuracy"],
                "cv_accuracy_std": baseline_selection["cv_accuracy_std"], "validation_metrics": baseline_metrics}]
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    with threadpool_limits(limits=4):
        for recipe, name in [("zones", "HOG + zones"), ("zones_profiles", "HOG + zones and profiles")]:
            width = 256 if recipe == "zones" else train_spatial.shape[1]
            x_train = combine_features(train_hog, train_spatial[:, :width])
            x_val = combine_features(val_hog, val_spatial[:, :width])
            print(f"Training 3-fold CV and validation: {name}", flush=True)
            scores = cross_validate(forest(BASELINE), x_train, y_train, cv=cv, n_jobs=1,
                                    scoring={"accuracy": "accuracy", "f1": "f1_macro"}, error_score="raise")
            model = forest(BASELINE).fit(x_train, y_train)
            metrics = classification_metrics(y_val, model.predict(x_val), names)
            results.append({"name": name, "recipe": recipe, "cv_accuracy": float(scores["test_accuracy"].mean()),
                            "cv_accuracy_std": float(scores["test_accuracy"].std()),
                            "cv_macro_f1": float(scores["test_f1"].mean()), "validation_metrics": metrics})
            print(f"  CV {scores['test_accuracy'].mean():.3%}, validation {metrics['accuracy']:.3%}", flush=True)
            del x_train, x_val, model
            gc.collect()

        winner = max(results, key=lambda row: (row["validation_metrics"]["accuracy"], row["recipe"] == "hog", row["cv_accuracy"]))
        improved = winner["recipe"] != "hog" and winner["validation_metrics"]["accuracy"] > baseline_metrics["accuracy"]
        if improved:
            width = 256 if winner["recipe"] == "zones" else train_spatial.shape[1]
            print(f"Fitting selected {winner['name']} for the dashboard...", flush=True)
            model = forest(BASELINE).fit(combine_features(train_hog, train_spatial[:, :width]), y_train)
            artifact = {"signature": signature, "model": model, "selection": winner, "improved": True}
            ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=ARTIFACT_PATH.parent, suffix=".tmp", delete=False) as temp:
                temp_path = Path(temp.name)
            try:
                joblib.dump(artifact, temp_path, compress=1)
                temp_path.replace(ARTIFACT_PATH)
            finally:
                temp_path.unlink(missing_ok=True)

    report = {"evaluated_at_utc": datetime.now(timezone.utc).isoformat(), "class_names": names,
              "protocol": "Training-only 3-fold CV and validation comparison. Official test not loaded.",
              "parameters": BASELINE, "candidates": results, "selected": winner["name"],
              "improved_validation": improved,
              "limitation": "Validation used for selection; writer identities unavailable."}
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Selected {winner['name']}. Report saved to {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
