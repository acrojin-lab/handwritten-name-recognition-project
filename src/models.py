"""Training-only KNN/SVM searches and K-means selection for name images."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import silhouette_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC, SVC


@dataclass
class TrainedClassifier:
    """Fitted estimator and the selected feature representation."""

    estimator: object
    feature_name: str
    best_params: dict[str, object]
    cv_mean: float
    cv_std: float


def _scaler(scaler_name: str):
    if scaler_name == "StandardScaler":
        return StandardScaler()
    if scaler_name == "MinMaxScaler":
        return MinMaxScaler()
    raise ValueError(f"Unsupported scaling method: {scaler_name}")


def _pipeline(
    classifier, *, scaler_name: str = "StandardScaler", pca_components: int = 80
) -> Pipeline:
    return Pipeline(
        [
            ("scale", _scaler(scaler_name)),
            ("pca", PCA(n_components=pca_components, svd_solver="randomized", random_state=42)),
            ("classifier", classifier),
        ]
    )


def fit_interactive_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    algorithm: str,
    scaler_name: str,
    neighbors: int = 5,
    kernel: str = "rbf",
    c_value: float = 300.0,
) -> TrainedClassifier:
    """Fit a dashboard experiment using training data and training-only CV."""
    if algorithm == "KNN":
        classifier = KNeighborsClassifier(n_neighbors=neighbors, weights="distance", metric="euclidean")
        components = 160
        params = {
            "pca__n_components": components,
            "classifier__n_neighbors": neighbors,
            "classifier__weights": "distance",
            "classifier__metric": "euclidean",
        }
    elif algorithm == "SVM":
        if kernel not in {"linear", "rbf"}:
            raise ValueError("SVM kernel must be linear or rbf.")
        classifier = (
            LinearSVC(C=c_value, dual="auto", max_iter=20000, random_state=42)
            if kernel == "linear"
            else SVC(kernel="rbf", C=c_value, gamma="scale", cache_size=512, random_state=42)
        )
        components = 120
        params = {
            "pca__n_components": components,
            "classifier": f"SVM(kernel={kernel})",
            "classifier__C": c_value,
        }
    else:
        raise ValueError(f"Unsupported classifier: {algorithm}")

    base = _pipeline(classifier, scaler_name=scaler_name, pca_components=components)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    scores = cross_val_score(base, x_train, y_train, scoring="accuracy", cv=cv, n_jobs=1)
    estimator = (
        CalibratedClassifierCV(
            estimator=base,
            method="sigmoid",
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=43),
            ensemble=False,
        )
        if algorithm == "SVM"
        else base
    )
    estimator.fit(x_train, y_train)
    return TrainedClassifier(
        estimator=estimator,
        feature_name="HOG (8x16)",
        best_params=params,
        cv_mean=float(scores.mean()),
        cv_std=float(scores.std()),
    )


def tune_classifiers(
    feature_sets: dict[str, np.ndarray],
    y_train: np.ndarray,
    *,
    n_jobs: int = 1,
    scaler_name: str = "StandardScaler",
) -> dict[str, TrainedClassifier]:
    """Compare Pixels/HOG with KNN/SVM using stratified CV on training rows."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    results: dict[str, TrainedClassifier] = {}
    parameter_grids = {
        "KNN": {
            "pca__n_components": [40, 80],
            "classifier__n_neighbors": [3, 5, 7, 9, 11],
            "classifier__weights": ["uniform", "distance"],
            "classifier__metric": ["cosine", "euclidean", "manhattan"],
        },
        "SVM": [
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
        ],
    }

    for feature_name, x_train in feature_sets.items():
        for classifier_name in ("KNN", "SVM"):
            if feature_name == "HOG (8x16)":
                # HOG KNN/SVM are filled below with settings selected in the wider CV search.
                continue
            n_iter = 8
            if classifier_name == "KNN":
                classifier = KNeighborsClassifier(metric="cosine")
                param_distributions = parameter_grids["KNN"]
            elif classifier_name == "SVM":
                # Compare linear and RBF SVM kernels and C on the train folds.
                classifier = LinearSVC(dual="auto", max_iter=20000, random_state=42)
                param_distributions = parameter_grids["SVM"]
            else:
                classifier = LinearSVC()
                param_distributions = parameter_grids["SVM"]
            print(
                f"Tuning {classifier_name} with {feature_name} features ({n_iter} candidates)...",
                flush=True,
            )
            search = RandomizedSearchCV(
                estimator=_pipeline(classifier, scaler_name=scaler_name),
                param_distributions=param_distributions,
                n_iter=n_iter,
                scoring="accuracy",
                cv=cv,
                n_jobs=n_jobs,
                pre_dispatch=1,
                refit=True,
                random_state=42,
                return_train_score=False,
                error_score="raise",
            )
            search.fit(x_train, y_train)

            estimator = search.best_estimator_
            if classifier_name == "SVM":
                probability_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=43)
                estimator = CalibratedClassifierCV(
                    estimator=estimator,
                    method="sigmoid",
                    cv=probability_cv,
                    ensemble=False,
                )
                estimator.fit(x_train, y_train)

            best_params = dict(search.best_params_)
            best_classifier = best_params.get("classifier")
            if best_classifier is not None:
                if isinstance(best_classifier, SVC):
                    best_params["classifier"] = f"SVC(kernel={best_classifier.kernel})"
                else:
                    best_params["classifier"] = type(best_classifier).__name__

            key = f"{classifier_name} ({feature_name})"
            best_index = int(search.best_index_)
            results[key] = TrainedClassifier(
                estimator=estimator,
                feature_name=feature_name,
                best_params=best_params,
                cv_mean=float(search.cv_results_["mean_test_score"][best_index]),
                cv_std=float(search.cv_results_["std_test_score"][best_index]),
            )

    # Keep the strongest independently searched HOG/SVM configurations available
    # as dashboard models, evaluated by CV on the dashboard's training set.
    advanced_feature_name = "HOG (8x16)"

    print("Evaluating HOG KNN…", flush=True)
    advanced_knn_base = _pipeline(
        KNeighborsClassifier(n_neighbors=5, weights="distance", metric="euclidean"),
        scaler_name=scaler_name,
        pca_components=160,
    )
    advanced_knn_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    advanced_knn_scores = cross_val_score(
        advanced_knn_base,
        feature_sets[advanced_feature_name],
        y_train,
        scoring="accuracy",
        cv=advanced_knn_cv,
        n_jobs=n_jobs,
    )
    advanced_knn_base.fit(feature_sets[advanced_feature_name], y_train)
    results["KNN (HOG 8x16)"] = TrainedClassifier(
        estimator=advanced_knn_base,
        feature_name=advanced_feature_name,
        best_params={
            "pca__n_components": 160,
            "classifier__n_neighbors": 5,
            "classifier__weights": "distance",
            "classifier__metric": "euclidean",
        },
        cv_mean=float(advanced_knn_scores.mean()),
        cv_std=float(advanced_knn_scores.std()),
    )

    print("Evaluating HOG SVM and calibrating probabilities…", flush=True)
    advanced_base = _pipeline(
        SVC(kernel="rbf", C=300.0, gamma="scale", cache_size=512, random_state=42),
        scaler_name=scaler_name,
        pca_components=120,
    )
    advanced_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    advanced_scores = cross_val_score(
        advanced_base,
        feature_sets[advanced_feature_name],
        y_train,
        scoring="accuracy",
        cv=advanced_cv,
        n_jobs=n_jobs,
    )
    advanced_probability_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=43)
    advanced_estimator = CalibratedClassifierCV(
        estimator=advanced_base,
        method="sigmoid",
        cv=advanced_probability_cv,
        ensemble=False,
    )
    advanced_estimator.fit(feature_sets[advanced_feature_name], y_train)
    results["SVM (HOG 8x16)"] = TrainedClassifier(
        estimator=advanced_estimator,
        feature_name=advanced_feature_name,
        best_params={
            "pca__n_components": 120,
            "classifier": "SVC(kernel=rbf)",
            "classifier__C": 300.0,
            "classifier__gamma": "scale",
        },
        cv_mean=float(advanced_scores.mean()),
        cv_std=float(advanced_scores.std()),
    )

    print("Evaluating HOG Random Forest…", flush=True)
    forest = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=4,
        random_state=42,
    )
    forest_scores = cross_val_score(
        forest,
        feature_sets[advanced_feature_name],
        y_train,
        scoring="accuracy",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        n_jobs=n_jobs,
    )
    forest.fit(feature_sets[advanced_feature_name], y_train)
    results["Random Forest (HOG 8x16)"] = TrainedClassifier(
        estimator=forest,
        feature_name=advanced_feature_name,
        best_params={
            "n_estimators": 200,
            "max_features": "sqrt",
            "min_samples_leaf": 2,
            "class_weight": "balanced_subsample",
            "dimensionality_reduction": "none",
        },
        cv_mean=float(forest_scores.mean()),
        cv_std=float(forest_scores.std()),
    )
    return results


def select_clusters(
    x_train_hog: np.ndarray,
    *,
    max_clusters: int = 25,
    pca_components: int = 30,
    silhouette_sample_size: int = 1000,
    scaler_name: str = "StandardScaler",
) -> tuple[Pipeline, KMeans, int, float, list[dict[str, float | int]], dict[int, KMeans]]:
    """Fit every candidate K on training HOG data and score with training-only silhouette."""
    print(f"Fitting K-means candidates through k={max_clusters}…", flush=True)
    transformer = Pipeline(
        [
            ("scale", _scaler(scaler_name)),
            ("pca", PCA(n_components=pca_components, svd_solver="randomized", random_state=42)),
        ]
    )
    transformed_train = transformer.fit_transform(x_train_hog)
    rows: list[dict[str, float | int]] = []
    best_model: KMeans | None = None
    best_k = 2
    best_silhouette = -1.0
    models_by_k: dict[int, KMeans] = {}

    upper_k = min(max_clusters, len(transformed_train) - 1)
    for k in range(2, upper_k + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(transformed_train)
        models_by_k[k] = model
        silhouette = float(
            silhouette_score(
                transformed_train,
                labels,
                sample_size=min(silhouette_sample_size, len(transformed_train)),
                random_state=42,
            )
        )
        rows.append({"k": k, "inertia": float(model.inertia_), "silhouette": silhouette})
        if silhouette > best_silhouette:
            best_model, best_k, best_silhouette = model, k, silhouette

    if best_model is None:
        raise ValueError("Could not fit any K-means candidate.")
    return transformer, best_model, best_k, best_silhouette, rows, models_by_k
