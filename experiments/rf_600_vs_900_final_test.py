"""Compare 600 vs 900 nested RF training examples on the same official test rows."""

from __future__ import annotations

import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import load_name_dataset
from src.evaluation import classification_metrics
from src.features import hog_feature_matrix


REPORT_PATH = PROJECT_ROOT / "reports" / "rf_600_vs_900_final_test.json"
BOOTSTRAP_REPLICATES = 1000


def make_forest():
    return RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=42,
    )


def stratified_indices(y_true, classes, rng):
    groups = [np.flatnonzero(y_true == name) for name in classes]
    return np.concatenate([rng.choice(group, size=len(group), replace=True) for group in groups])


def main() -> None:
    print("Loading the official test split and 900 nested training examples/name...", flush=True)
    dataset = load_name_dataset(
        train_per_class=900,
        validation_per_class=0,
        test_per_class=200,
        load_validation=False,
        load_test=True,
        seed=42,
    )
    y_train, y_test, class_names = dataset.y_train, dataset.y_test, dataset.class_names
    test_class_counts = dataset.selected_test_counts
    print("Extracting HOG 8x16 features...", flush=True)
    x_train_900 = hog_feature_matrix(dataset.x_train, pixels_per_cell=(8, 16))
    x_test = hog_feature_matrix(dataset.x_test, pixels_per_cell=(8, 16))
    del dataset
    gc.collect()

    baseline_end = 350 * len(class_names)
    extra_per_class_in_900 = 900 - 350
    extra_needed_per_class_in_600 = 600 - 350
    train_indices_600 = np.concatenate(
        [
            np.arange(baseline_end),
            *[
                np.arange(
                    baseline_end + class_index * extra_per_class_in_900,
                    baseline_end
                    + class_index * extra_per_class_in_900
                    + extra_needed_per_class_in_600,
                )
                for class_index in range(len(class_names))
            ],
        ]
    )
    x_train_600 = x_train_900[train_indices_600]
    y_train_600 = y_train[train_indices_600]
    results = {}
    predictions = {}
    for label, x_train, y in [
        ("600 examples/name", x_train_600, y_train_600),
        ("900 examples/name", x_train_900, y_train),
    ]:
        print(f"Training and scoring {label}...", flush=True)
        model = make_forest().fit(x_train, y)
        pred = model.predict(x_test)
        predictions[label] = pred
        metrics = classification_metrics(y_test, pred, class_names)
        results[label] = {
            "training_images": int(len(y)),
            "training_images_per_class": int(len(y) // len(class_names)),
            "parameters": {
                "feature": "raw HOG (8x16)",
                "n_estimators": 200,
                "max_features": "sqrt",
                "min_samples_leaf": 2,
                "class_weight": "balanced_subsample",
            },
            "official_test_metrics": metrics,
        }
        print(
            f"  test accuracy={metrics['accuracy']:.3f}; macro F1={metrics['macro_f1']:.3f}",
            flush=True,
        )
        del model, pred
        gc.collect()

    rng = np.random.default_rng(90210)
    delta_accuracy = np.empty(BOOTSTRAP_REPLICATES)
    delta_macro_f1 = np.empty(BOOTSTRAP_REPLICATES)
    for i in range(BOOTSTRAP_REPLICATES):
        idx = stratified_indices(y_test, class_names, rng)
        pred_600 = predictions["600 examples/name"][idx]
        pred_900 = predictions["900 examples/name"][idx]
        truth = y_test[idx]
        delta_accuracy[i] = accuracy_score(truth, pred_900) - accuracy_score(truth, pred_600)
        delta_macro_f1[i] = f1_score(
            truth, pred_900, labels=class_names, average="macro", zero_division=0
        ) - f1_score(truth, pred_600, labels=class_names, average="macro", zero_division=0)

    report = {
        "dataset": "Kaggle Handwriting Recognition",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "test_split": "Official written_name_test_v2.csv, same sampled rows for both models.",
            "test_used_for_model_selection": False,
            "training_comparison": "The 600/name sample is nested inside the 900/name sample; the larger model adds 300 train images per name.",
            "writer_ids_available": False,
            "generalization_limit": "Sample-disjoint; writer-independent performance cannot be established.",
            "bootstrap": f"{BOOTSTRAP_REPLICATES} paired stratified resamples of test images.",
        },
        "class_names": class_names,
        "test_images": int(len(y_test)),
        "test_sample_cap_per_class": 200,
        "test_class_counts": test_class_counts,
        "models": results,
        "paired_change_900_vs_600": {
            "accuracy_point_change": float(
                results["900 examples/name"]["official_test_metrics"]["accuracy"]
                - results["600 examples/name"]["official_test_metrics"]["accuracy"]
            ),
            "macro_f1_point_change": float(
                results["900 examples/name"]["official_test_metrics"]["macro_f1"]
                - results["600 examples/name"]["official_test_metrics"]["macro_f1"]
            ),
            "accuracy_95pct_paired_stratified_bootstrap_ci": np.percentile(
                delta_accuracy, [2.5, 97.5]
            ).tolist(),
            "macro_f1_95pct_paired_stratified_bootstrap_ci": np.percentile(
                delta_macro_f1, [2.5, 97.5]
            ).tolist(),
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report to {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
