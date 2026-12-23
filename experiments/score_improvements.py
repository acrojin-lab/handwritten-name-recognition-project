"""Compare larger samples and alternate handcrafted features on fixed splits."""

from __future__ import annotations

import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import load_name_dataset
from src.evaluation import classification_metrics
from src.features import hog_feature_matrix, hog_zoning_feature_matrix


REPORT_PATH = PROJECT_ROOT / "reports" / "improvement_sweep.json"
TRAIN_PER_CLASS = 350
VALIDATION_PER_CLASS = 200
SEARCH_ITERATIONS = 8


def _classifier_search(x_train: np.ndarray, y_train: np.ndarray, name: str):
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("pca", PCA(svd_solver="randomized", random_state=42)),
            ("classifier", KNeighborsClassifier()),
        ]
    )
    if name == "KNN":
        parameters = {
            "pca__n_components": [40, 80],
            "classifier__n_neighbors": [3, 5, 7, 9, 11],
            "classifier__weights": ["distance", "uniform"],
            "classifier__metric": ["cosine", "euclidean", "manhattan"],
        }
    else:
        parameters = [
            {
                "pca__n_components": [40, 80],
                "classifier": [LinearSVC(dual="auto", max_iter=20000, random_state=42)],
                "classifier__C": [0.1, 1.0, 10.0, 100.0],
            },
            {
                "pca__n_components": [40, 80],
                "classifier": [SVC(kernel="rbf", cache_size=512, random_state=42)],
                "classifier__C": [0.1, 1.0, 10.0, 100.0],
            },
        ]

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=parameters,
        n_iter=SEARCH_ITERATIONS,
        scoring="accuracy",
        cv=cv,
        n_jobs=1,
        pre_dispatch=1,
        refit=True,
        random_state=42,
        return_train_score=False,
        error_score="raise",
    )
    search.fit(x_train, y_train)
    best_classifier = search.best_params_.get("classifier")
    params = dict(search.best_params_)
    if best_classifier is not None:
        if isinstance(best_classifier, SVC):
            params["classifier"] = f"SVC(kernel={best_classifier.kernel})"
        else:
            params["classifier"] = type(best_classifier).__name__
    return search, params


def main() -> None:
    print("Loading 350 training and up to 200 validation images per name...", flush=True)
    dataset = load_name_dataset(
        train_per_class=TRAIN_PER_CLASS,
        validation_per_class=VALIDATION_PER_CLASS,
        load_test=False,
    )
    print(
        f"Loaded {len(dataset.y_train)} train and {len(dataset.y_validation)} validation images "
        f"across {len(dataset.class_names)} labels.",
        flush=True,
    )

    variants = {
        "HOG 8x8": lambda images: hog_feature_matrix(images, pixels_per_cell=(8, 8)),
        "HOG 8x16": lambda images: hog_feature_matrix(images, pixels_per_cell=(8, 16)),
        "HOG 8x8 + zoning": hog_zoning_feature_matrix,
    }
    results: list[dict] = []
    for feature_name, extractor in variants.items():
        print(f"Extracting {feature_name}...", flush=True)
        x_train = extractor(dataset.x_train)
        x_validation = extractor(dataset.x_validation)
        for classifier_name in ("KNN", "SVM"):
            print(f"  Searching {classifier_name} ({feature_name})...", flush=True)
            search, best_params = _classifier_search(x_train, dataset.y_train, classifier_name)
            prediction = search.best_estimator_.predict(x_validation)
            metrics = classification_metrics(dataset.y_validation, prediction, dataset.class_names)
            results.append(
                {
                    "model": f"{classifier_name} ({feature_name})",
                    "feature_representation": feature_name,
                    "classifier": classifier_name,
                    "training_images": int(len(dataset.y_train)),
                    "validation_images": int(len(dataset.y_validation)),
                    "cross_validation_accuracy_mean": float(search.best_score_),
                    "cross_validation_accuracy_std": float(
                        search.cv_results_["std_test_score"][search.best_index_]
                    ),
                    "best_parameters": best_params,
                    **metrics,
                }
            )
            print(
                f"    CV={search.best_score_:.3f}; validation accuracy={metrics['accuracy']:.3f}; "
                f"macro F1={metrics['macro_f1']:.3f}; params={best_params}",
                flush=True,
            )
            del search, prediction, metrics
        del x_train, x_validation
        gc.collect()

    results.sort(key=lambda row: (row["accuracy"], row["macro_f1"]), reverse=True)
    report = {
        "dataset": "Kaggle Handwriting Recognition",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "class_names": dataset.class_names,
        "protocol": {
            "class_selection": "Top 12 labels chosen using training counts only",
            "training_per_class_cap": TRAIN_PER_CLASS,
            "validation_per_class_cap": VALIDATION_PER_CLASS,
            "validation_uses_all_available_samples_up_to_cap": True,
            "cross_validation": "3-fold stratified CV on training split only",
            "search": f"RandomizedSearchCV, {SEARCH_ITERATIONS} candidates per model and feature set",
            "writer_ids_available": False,
        },
        "results_ranked_by_validation_accuracy": results,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {REPORT_PATH}")
    print("Top results:")
    for row in results[:4]:
        print(
            f"  {row['model']}: accuracy={row['accuracy']:.3f}, "
            f"macro F1={row['macro_f1']:.3f}, CV={row['cross_validation_accuracy_mean']:.3f}"
        )


if __name__ == "__main__":
    main()
