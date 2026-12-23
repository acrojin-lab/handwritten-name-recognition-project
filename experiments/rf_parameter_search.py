"""Focused Random Forest search on training CV, validation selection, then one test evaluation."""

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
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import _load_images, _read_rows, _sample_rows, load_name_dataset, resolve_archive
from src.evaluation import classification_metrics
from src.features import hog_feature_matrix


REPORT_PATH = PROJECT_ROOT / "reports" / "rf_parameter_search.json"
SEARCH_ITERATIONS = 18
TOP_CANDIDATES_FOR_VALIDATION = 4
BOOTSTRAP_REPLICATES = 1000


def baseline_forest():
    return RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        bootstrap=True,
        n_jobs=1,
        random_state=42,
    )


def stratified_indices(y_true, class_names, rng):
    groups = [np.flatnonzero(y_true == name) for name in class_names]
    return np.concatenate([rng.choice(group, size=len(group), replace=True) for group in groups])


def paired_bootstrap(y_true, pred_baseline, pred_candidate, class_names):
    rng = np.random.default_rng(4371)
    accuracy_delta = np.empty(BOOTSTRAP_REPLICATES)
    macro_f1_delta = np.empty(BOOTSTRAP_REPLICATES)
    for i in range(BOOTSTRAP_REPLICATES):
        idx = stratified_indices(y_true, class_names, rng)
        truth = y_true[idx]
        accuracy_delta[i] = accuracy_score(truth, pred_candidate[idx]) - accuracy_score(
            truth, pred_baseline[idx]
        )
        macro_f1_delta[i] = f1_score(
            truth, pred_candidate[idx], labels=class_names, average="macro", zero_division=0
        ) - f1_score(
            truth, pred_baseline[idx], labels=class_names, average="macro", zero_division=0
        )
    return {
        "accuracy_95pct_paired_stratified_bootstrap_ci": np.percentile(
            accuracy_delta, [2.5, 97.5]
        ).tolist(),
        "macro_f1_95pct_paired_stratified_bootstrap_ci": np.percentile(
            macro_f1_delta, [2.5, 97.5]
        ).tolist(),
    }


def load_official_test(class_names):
    with zipfile.ZipFile(resolve_archive()) as archive:
        rows = _read_rows(archive, "written_name_test_v2.csv")
        selected_rows = _sample_rows(rows, class_names, max_per_class=200, seed=44)
        return _load_images(archive, selected_rows, image_directory="test_v2/test")


def json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


def main() -> None:
    print("Loading 900 training and validation images/name; official test is not loaded...", flush=True)
    dataset = load_name_dataset(
        train_per_class=900,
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
    search = RandomizedSearchCV(
        estimator=baseline_forest(),
        param_distributions={
            "n_estimators": [200, 300, 400],
            "max_features": ["sqrt", 0.1, 0.15, 0.2, 0.3],
            "min_samples_leaf": [1, 2, 3, 4, 6],
            "min_samples_split": [2, 5, 10],
            "max_depth": [None, 40, 70, 100],
            "class_weight": [None, "balanced_subsample"],
            "max_samples": [0.75, 0.9, 1.0],
        },
        n_iter=SEARCH_ITERATIONS,
        scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
        refit="accuracy",
        cv=cv,
        n_jobs=1,
        pre_dispatch=1,
        random_state=711,
        verbose=2,
        return_train_score=False,
        error_score="raise",
    )
    print(
        f"Searching {SEARCH_ITERATIONS} RF candidates with stratified 3-fold CV; "
        "validation and test labels are not used for this search...",
        flush=True,
    )
    search.fit(x_train, y_train)

    cv_results = search.cv_results_
    order = np.argsort(cv_results["rank_test_accuracy"])
    candidates = []
    seen = set()
    for index in order:
        params = {key.replace("classifier__", ""): json_value(value) for key, value in cv_results["params"][index].items()}
        fingerprint = json.dumps(params, sort_keys=True)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        candidates.append(
            {
                "parameters": params,
                "cv_accuracy_mean": float(cv_results["mean_test_accuracy"][index]),
                "cv_accuracy_std": float(cv_results["std_test_accuracy"][index]),
                "cv_macro_f1_mean": float(cv_results["mean_test_macro_f1"][index]),
                "cv_macro_f1_std": float(cv_results["std_test_macro_f1"][index]),
                "cv_rank_accuracy": int(cv_results["rank_test_accuracy"][index]),
            }
        )
        if len(candidates) >= TOP_CANDIDATES_FOR_VALIDATION:
            break

    print("Scoring the top CV candidates and the existing baseline on held-out validation...", flush=True)
    validation_candidates = []
    for candidate in candidates:
        model = RandomForestClassifier(
            **candidate["parameters"], n_jobs=1, random_state=42, bootstrap=True
        )
        model.fit(x_train, y_train)
        metrics = classification_metrics(
            y_validation, model.predict(x_validation), class_names
        )
        validation_candidates.append(
            {
                **candidate,
                "validation_metrics": metrics,
            }
        )
        print(
            f"  CV rank {candidate['cv_rank_accuracy']}: "
            f"CV={candidate['cv_accuracy_mean']:.3f}; "
            f"validation={metrics['accuracy']:.3f}; macro F1={metrics['macro_f1']:.3f}; "
            f"params={candidate['parameters']}",
            flush=True,
        )
        del model
        gc.collect()

    baseline_params = {
        "n_estimators": 200,
        "max_features": "sqrt",
        "min_samples_leaf": 2,
        "min_samples_split": 2,
        "max_depth": None,
        "class_weight": "balanced_subsample",
        "max_samples": None,
    }
    print("Scoring the existing baseline with the same 3-fold CV and validation split...", flush=True)
    baseline_scores = cross_val_score(
        baseline_forest(), x_train, y_train, scoring="accuracy", cv=cv, n_jobs=1
    )
    baseline_model = baseline_forest().fit(x_train, y_train)
    baseline_validation = classification_metrics(
        y_validation, baseline_model.predict(x_validation), class_names
    )
    print(
        f"  Current baseline CV={baseline_scores.mean():.3f} ± {baseline_scores.std():.3f}; "
        f"validation={baseline_validation['accuracy']:.3f}; "
        f"macro F1={baseline_validation['macro_f1']:.3f}",
        flush=True,
    )
    del baseline_model
    gc.collect()

    baseline_selection = {
        "parameters": baseline_params,
        "cv_accuracy_mean": float(baseline_scores.mean()),
        "validation_metrics": baseline_validation,
    }
    selection_options = [baseline_selection, *validation_candidates]
    best_candidate = max(
        selection_options,
        key=lambda item: (
            item["validation_metrics"]["accuracy"],
            item["cv_accuracy_mean"],
            item["validation_metrics"]["macro_f1"],
        ),
    )
    selected_params = best_candidate["parameters"]
    selection_reason = (
        "Existing baseline won the validation comparison."
        if best_candidate is baseline_selection
        else "Selected by highest validation accuracy among top training-CV candidates; CV accuracy breaks ties."
    )
    print(f"Selected parameters: {selected_params}. Loading official test only now...", flush=True)

    x_test_images, y_test, test_filenames = load_official_test(class_names)
    test_class_counts = {name: int(np.sum(y_test == name)) for name in class_names}
    x_test = hog_feature_matrix(x_test_images, pixels_per_cell=(8, 16))
    del x_test_images
    gc.collect()

    results = {}
    predictions = {}
    final_configs = {
        "Current baseline": baseline_params,
        "Selected RF search model": selected_params,
    }
    for name, params in final_configs.items():
        model = RandomForestClassifier(**params, n_jobs=1, random_state=42, bootstrap=True)
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        predictions[name] = prediction
        metrics = classification_metrics(y_test, prediction, class_names)
        results[name] = {"parameters": params, "official_test_metrics": metrics}
        print(f"{name}: test accuracy={metrics['accuracy']:.3f}; macro F1={metrics['macro_f1']:.3f}", flush=True)
        del model, prediction
        gc.collect()

    paired = paired_bootstrap(
        y_test,
        predictions["Current baseline"],
        predictions["Selected RF search model"],
        class_names,
    )
    paired.update(
        {
            "accuracy_point_change": float(
                results["Selected RF search model"]["official_test_metrics"]["accuracy"]
                - results["Current baseline"]["official_test_metrics"]["accuracy"]
            ),
            "macro_f1_point_change": float(
                results["Selected RF search model"]["official_test_metrics"]["macro_f1"]
                - results["Current baseline"]["official_test_metrics"]["macro_f1"]
            ),
        }
    )

    report = {
        "dataset": "Kaggle Handwriting Recognition",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "training_split": "Official training CSV, 900 nested examples/name.",
            "cross_validation": "Stratified 3-fold; parameter search scores accuracy and macro F1.",
            "validation_split": "Official validation CSV, used only after CV to choose among the top four CV candidates and the baseline.",
            "test_split": "Official test CSV, loaded only after model selection; identical test rows for baseline and selected model.",
            "selection_reason": selection_reason,
            "writer_ids_available": False,
            "generalization_limit": "Sample-disjoint; writer-independent generalization cannot be established.",
        },
        "class_names": class_names,
        "train_images": int(len(y_train)),
        "validation_images": int(len(y_validation)),
        "test_images": int(len(y_test)),
        "test_class_counts": test_class_counts,
        "search_iterations": SEARCH_ITERATIONS,
        "top_cv_candidates": candidates,
        "validation_comparison": {
            "current_baseline": {
                "cross_validation_accuracy_mean": float(baseline_scores.mean()),
                "cross_validation_accuracy_std": float(baseline_scores.std()),
                "validation_metrics": baseline_validation,
            },
            "top_cv_candidates": validation_candidates,
        },
        "selected_parameters": selected_params,
        "models": results,
        "paired_test_difference": paired,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report to {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
