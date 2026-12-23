"""Use training CV/validation to choose RF tree count, then compare 900 vs 1000 samples/name."""

from __future__ import annotations

import gc
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import _load_images, _read_rows, _sample_rows, load_name_dataset, resolve_archive
from src.evaluation import classification_metrics
from src.features import hog_feature_matrix


REPORT_PATH = PROJECT_ROOT / "reports" / "rf_900_vs_1000.json"
BOOTSTRAP_REPLICATES = 1000
MAX_PER_CLASS = 1000


def make_forest(n_estimators: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=42,
    )


def paired_bootstrap(y_true, pred_small, pred_large, classes):
    rng = np.random.default_rng(9001)
    groups = [np.flatnonzero(y_true == name) for name in classes]
    accuracy_delta = np.empty(BOOTSTRAP_REPLICATES)
    f1_delta = np.empty(BOOTSTRAP_REPLICATES)
    for i in range(BOOTSTRAP_REPLICATES):
        indices = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        truth = y_true[indices]
        accuracy_delta[i] = accuracy_score(truth, pred_large[indices]) - accuracy_score(
            truth, pred_small[indices]
        )
        f1_delta[i] = f1_score(
            truth, pred_large[indices], labels=classes, average="macro", zero_division=0
        ) - f1_score(truth, pred_small[indices], labels=classes, average="macro", zero_division=0)
    return {
        "accuracy_95pct_paired_stratified_bootstrap_ci": np.percentile(
            accuracy_delta, [2.5, 97.5]
        ).tolist(),
        "macro_f1_95pct_paired_stratified_bootstrap_ci": np.percentile(
            f1_delta, [2.5, 97.5]
        ).tolist(),
    }


def load_official_test(class_names):
    with zipfile.ZipFile(resolve_archive()) as archive:
        rows = _read_rows(archive, "written_name_test_v2.csv")
        selected = _sample_rows(rows, class_names, max_per_class=200, seed=44)
        return _load_images(archive, selected, image_directory="test_v2/test")


def main() -> None:
    print("Loading 1000 training and validation examples/name; test is not loaded yet...", flush=True)
    dataset = load_name_dataset(
        train_per_class=MAX_PER_CLASS,
        validation_per_class=200,
        load_test=False,
        seed=42,
    )
    y_train, y_validation, class_names = dataset.y_train, dataset.y_validation, dataset.class_names
    print("Extracting HOG 8x16 features...", flush=True)
    x_train = hog_feature_matrix(dataset.x_train, pixels_per_cell=(8, 16))
    x_validation = hog_feature_matrix(dataset.x_validation, pixels_per_cell=(8, 16))
    del dataset
    gc.collect()

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    screening = {}
    for n_estimators in (200, 300):
        print(f"CV and validation with {n_estimators} trees...", flush=True)
        model = make_forest(n_estimators)
        scores = cross_val_score(model, x_train, y_train, scoring="accuracy", cv=cv, n_jobs=1)
        model.fit(x_train, y_train)
        metrics = classification_metrics(y_validation, model.predict(x_validation), class_names)
        screening[str(n_estimators)] = {
            "cross_validation_accuracy_mean": float(scores.mean()),
            "cross_validation_accuracy_std": float(scores.std()),
            "validation_metrics": metrics,
        }
        print(
            f"  CV={scores.mean():.3f} ± {scores.std():.3f}; "
            f"validation accuracy={metrics['accuracy']:.3f}; macro F1={metrics['macro_f1']:.3f}",
            flush=True,
        )
        del model, scores
        gc.collect()

    selected_trees = max(
        (200, 300),
        key=lambda n: (
            screening[str(n)]["validation_metrics"]["accuracy"],
            screening[str(n)]["cross_validation_accuracy_mean"],
        ),
    )
    print(
        f"Selected {selected_trees} trees using validation accuracy and CV; loading official test now...",
        flush=True,
    )
    x_test_images, y_test, test_filenames = load_official_test(class_names)
    test_class_counts = {name: int(np.sum(y_test == name)) for name in class_names}
    x_test = hog_feature_matrix(x_test_images, pixels_per_cell=(8, 16))
    del x_test_images
    gc.collect()

    base_end = 350 * len(class_names)
    extra_900_per_class = 900 - 350
    extra_1000_per_class = 1000 - 350
    indices_900 = np.concatenate(
        [
            np.arange(base_end),
            *[
                np.arange(
                    base_end + ci * extra_1000_per_class,
                    base_end + ci * extra_1000_per_class + extra_900_per_class,
                )
                for ci in range(len(class_names))
            ],
        ]
    )
    results = {}
    predictions = {}
    for label, indices in (
        ("900 examples/name", indices_900),
        ("1000 examples/name", np.arange(len(y_train))),
    ):
        print(f"Final test evaluation: {label}, {selected_trees} trees...", flush=True)
        model = make_forest(selected_trees).fit(x_train[indices], y_train[indices])
        prediction = model.predict(x_test)
        predictions[label] = prediction
        results[label] = {
            "training_images_per_class": int(len(indices) // len(class_names)),
            "parameters": {
                "features": "raw HOG (8x16)",
                "n_estimators": selected_trees,
                "max_features": "sqrt",
                "min_samples_leaf": 2,
                "class_weight": "balanced_subsample",
            },
            "official_test_metrics": classification_metrics(y_test, prediction, class_names),
        }
        metric = results[label]["official_test_metrics"]
        print(f"  test accuracy={metric['accuracy']:.3f}; macro F1={metric['macro_f1']:.3f}", flush=True)
        del model, prediction
        gc.collect()

    paired = paired_bootstrap(
        y_test,
        predictions["900 examples/name"],
        predictions["1000 examples/name"],
        class_names,
    )
    paired.update(
        {
            "accuracy_point_change": float(
                results["1000 examples/name"]["official_test_metrics"]["accuracy"]
                - results["900 examples/name"]["official_test_metrics"]["accuracy"]
            ),
            "macro_f1_point_change": float(
                results["1000 examples/name"]["official_test_metrics"]["macro_f1"]
                - results["900 examples/name"]["official_test_metrics"]["macro_f1"]
            ),
        }
    )
    report = {
        "dataset": "Kaggle Handwriting Recognition",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "training_split": "Official written_name_train_v2.csv; 1000/name nested sample.",
            "validation_split": "Official validation CSV, up to 200/name; used to select between 200 and 300 trees.",
            "test_split": "Official test CSV, loaded only after selection; same rows for both data sizes.",
            "writer_ids_available": False,
            "generalization_limit": "Sample-disjoint; writer-independent performance cannot be established.",
            "training_comparison": "The 900/name sample is nested within the 1000/name sample.",
        },
        "class_names": class_names,
        "test_images": int(len(y_test)),
        "test_class_counts": test_class_counts,
        "selected_n_estimators": selected_trees,
        "tree_count_screen": screening,
        "models": results,
        "paired_change_1000_vs_900": paired,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report to {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
