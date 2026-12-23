"""Search more HOG/SVM settings on extra training data and a fresh holdout."""

from __future__ import annotations

import gc
import json
import numpy as np
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from sklearn.decomposition import PCA
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import _load_images, _read_rows, load_name_dataset, resolve_archive
from src.evaluation import classification_metrics
from src.features import hog_feature_matrix


REPORT_PATH = PROJECT_ROOT / "reports" / "advanced_hog_search.json"
PREVIOUSLY_USED_TRAIN_PER_CLASS = 350
NEW_TRAIN_PER_CLASS = 600
FRESH_HOLDOUT_PER_CLASS = 200
SEARCH_ITERATIONS = 12


def load_fresh_split():
    """Use unseen rows from the original train CSV, excluding the previous sample."""
    prior = load_name_dataset(
        train_per_class=PREVIOUSLY_USED_TRAIN_PER_CLASS,
        validation_per_class=0,
        load_validation=False,
        load_test=False,
        seed=42,
    )
    previously_used = set(prior.train_filenames)
    by_class: dict[str, list[tuple[str, str]]] = defaultdict(list)
    with zipfile.ZipFile(resolve_archive()) as archive:
        all_rows = _read_rows(archive, "written_name_train_v2.csv")
        for row in all_rows:
            if row[1] in prior.class_names and row[0] not in previously_used:
                by_class[row[1]].append(row)

        train_rows: list[tuple[str, str]] = []
        holdout_rows: list[tuple[str, str]] = []
        rng = np.random.default_rng(2027)
        for name in prior.class_names:
            members = by_class[name]
            needed = NEW_TRAIN_PER_CLASS + FRESH_HOLDOUT_PER_CLASS
            if len(members) < needed:
                raise ValueError(f"Only {len(members)} unused samples remain for {name}; need {needed}.")
            order = rng.permutation(len(members))
            train_rows.extend(members[int(index)] for index in order[:NEW_TRAIN_PER_CLASS])
            holdout_rows.extend(
                members[int(index)]
                for index in order[NEW_TRAIN_PER_CLASS:needed]
            )

        x_train, y_train, train_filenames = _load_images(
            archive, train_rows, image_directory="train_v2/train"
        )
        x_holdout, y_holdout, holdout_filenames = _load_images(
            archive, holdout_rows, image_directory="train_v2/train"
        )

    class_names = prior.class_names
    del prior, all_rows, by_class
    gc.collect()
    return x_train, y_train, x_holdout, y_holdout, train_filenames, holdout_filenames, class_names


def search_model(x_train, y_train, classifier_name: str):
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    if classifier_name == "KNN":
        estimator = KNeighborsClassifier()
        distributions = {
            "pca__n_components": [80, 120, 160],
            "classifier__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
            "classifier__weights": ["uniform", "distance"],
            "classifier__metric": ["cosine", "euclidean", "manhattan"],
        }
    else:
        estimator = SVC(kernel="rbf", cache_size=512, random_state=42)
        distributions = {
            "pca__n_components": [80, 120, 160],
            "classifier__C": [1.0, 10.0, 50.0, 100.0, 300.0],
            "classifier__gamma": ["scale", 0.0001, 0.001, 0.01, 0.1],
        }

    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("pca", PCA(svd_solver="randomized", random_state=42)),
            ("classifier", estimator),
        ]
    )
    search = RandomizedSearchCV(
        pipeline,
        param_distributions=distributions,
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
    return search


def main() -> None:
    print("Building a fresh split from previously unused training rows...", flush=True)
    x_train, y_train, x_holdout, y_holdout, train_files, holdout_files, class_names = load_fresh_split()
    print(
        f"Fresh train={len(y_train)}; fresh holdout={len(y_holdout)}; "
        f"classes={len(class_names)}.",
        flush=True,
    )
    print("Extracting 8x16 HOG features...", flush=True)
    x_train_hog = hog_feature_matrix(x_train, pixels_per_cell=(8, 16))
    x_holdout_hog = hog_feature_matrix(x_holdout, pixels_per_cell=(8, 16))
    del x_train, x_holdout
    gc.collect()

    results = {}
    for classifier_name in ("KNN", "SVM"):
        print(f"Searching {classifier_name} on fresh training data...", flush=True)
        search = search_model(x_train_hog, y_train, classifier_name)
        prediction = search.best_estimator_.predict(x_holdout_hog)
        metrics = classification_metrics(y_holdout, prediction, class_names)
        results[classifier_name] = {
            "best_parameters": {
                key: value.item() if hasattr(value, "item") else value
                for key, value in search.best_params_.items()
            },
            "cross_validation_accuracy_mean": float(search.best_score_),
            "cross_validation_accuracy_std": float(
                search.cv_results_["std_test_score"][search.best_index_]
            ),
            "fresh_holdout_metrics": metrics,
        }
        print(
            f"{classifier_name}: CV={search.best_score_:.3f}; "
            f"fresh holdout accuracy={metrics['accuracy']:.3f}; "
            f"macro F1={metrics['macro_f1']:.3f}; params={search.best_params_}",
            flush=True,
        )
        del search, prediction
        gc.collect()

    report = {
        "dataset": "Kaggle Handwriting Recognition",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "class_names": class_names,
        "protocol": {
            "feature_representation": "HOG, 8x16 pixels per cell",
            "training_rows_per_class": NEW_TRAIN_PER_CLASS,
            "fresh_holdout_rows_per_class": FRESH_HOLDOUT_PER_CLASS,
            "prior_training_images_excluded_per_class": PREVIOUSLY_USED_TRAIN_PER_CLASS,
            "fresh_holdout_source": "Unused rows from written_name_train_v2.csv; separate from Kaggle validation/test splits",
            "cross_validation": "3-fold stratified CV on fresh training rows only",
            "writer_ids_available": False,
            "test_split_used": False,
        },
        "sample_counts": {"train": len(y_train), "fresh_holdout": len(y_holdout)},
        "classes": {
            name: {
                "train": sum(label == name for label in y_train),
                "fresh_holdout": sum(label == name for label in y_holdout),
            }
            for name in class_names
        },
        "models": results,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {REPORT_PATH}")


if __name__ == "__main__":
    main()
