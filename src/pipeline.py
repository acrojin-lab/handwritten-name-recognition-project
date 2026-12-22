"""End-to-end train/evaluate preparation shared by CLI and Streamlit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import adjusted_rand_score

from src.dataset import NameDataset, load_name_dataset
from src.evaluation import classification_metrics
from src.features import extract_feature_sets
from src.models import TrainedClassifier, select_clusters, tune_classifiers


@dataclass
class ProjectRun:
    dataset: NameDataset
    train_features: dict[str, np.ndarray]
    validation_features: dict[str, np.ndarray]
    test_features: dict[str, np.ndarray]
    classifiers: dict[str, TrainedClassifier]
    classifier_metrics: dict[str, dict]
    classifier_test_metrics: dict[str, dict]
    cluster_transformer: object
    cluster_model: object
    cluster_models: dict[int, object]
    selected_k: int
    selected_silhouette: float
    cluster_search: list[dict[str, float | int]]
    validation_cluster_ari: float
    test_cluster_ari: float
    validation_cluster_ari_by_k: dict[int, float]
    test_cluster_ari_by_k: dict[int, float]


def prepare_project(
    *,
    num_classes: int = 25,
    train_per_class: int = 900,
    validation_per_class: int = 200,
    scaler_name: str = "StandardScaler",
    include_pixels: bool = False,
) -> ProjectRun:
    print(f"Loading {num_classes} names, up to {train_per_class} training images per name…", flush=True)
    dataset = load_name_dataset(
        num_classes=num_classes,
        train_per_class=train_per_class,
        validation_per_class=validation_per_class,
        compact_images=True,
    )
    print("Extracting handwriting features…", flush=True)
    train_features = extract_feature_sets(dataset.x_train, include_pixels=include_pixels)
    validation_features = extract_feature_sets(dataset.x_validation, include_pixels=include_pixels)
    test_features = extract_feature_sets(dataset.x_test, include_pixels=include_pixels)

    classifiers = tune_classifiers(train_features, dataset.y_train, scaler_name=scaler_name)
    classifier_metrics: dict[str, dict] = {}
    classifier_test_metrics: dict[str, dict] = {}
    for name, trained in classifiers.items():
        prediction = trained.estimator.predict(validation_features[trained.feature_name])
        classifier_metrics[name] = classification_metrics(
            dataset.y_validation, prediction, dataset.class_names
        )
        test_prediction = trained.estimator.predict(test_features[trained.feature_name])
        classifier_test_metrics[name] = classification_metrics(
            dataset.y_test, test_prediction, dataset.class_names
        )

    (
        cluster_transformer,
        cluster_model,
        selected_k,
        selected_silhouette,
        cluster_search,
        cluster_models,
    ) = (
        # Fit clustering only after the classifiers have been evaluated.
        select_clusters(train_features["HOG (8x16)"], scaler_name=scaler_name)
    )
    validation_cluster_ari_by_k: dict[int, float] = {}
    test_cluster_ari_by_k: dict[int, float] = {}
    validation_cluster_features = cluster_transformer.transform(validation_features["HOG (8x16)"])
    test_cluster_features = cluster_transformer.transform(test_features["HOG (8x16)"])
    for k, model in cluster_models.items():
        validation_clusters = model.predict(validation_cluster_features)
        test_clusters = model.predict(test_cluster_features)
        validation_cluster_ari_by_k[k] = float(
            adjusted_rand_score(dataset.y_validation, validation_clusters)
        )
        test_cluster_ari_by_k[k] = float(adjusted_rand_score(dataset.y_test, test_clusters))
    validation_cluster_ari = validation_cluster_ari_by_k[selected_k]
    test_cluster_ari = test_cluster_ari_by_k[selected_k]

    return ProjectRun(
        dataset=dataset,
        train_features=train_features,
        validation_features=validation_features,
        test_features=test_features,
        classifiers=classifiers,
        classifier_metrics=classifier_metrics,
        classifier_test_metrics=classifier_test_metrics,
        cluster_transformer=cluster_transformer,
        cluster_model=cluster_model,
        cluster_models=cluster_models,
        selected_k=selected_k,
        selected_silhouette=selected_silhouette,
        cluster_search=cluster_search,
        validation_cluster_ari=validation_cluster_ari,
        test_cluster_ari=test_cluster_ari,
        validation_cluster_ari_by_k=validation_cluster_ari_by_k,
        test_cluster_ari_by_k=test_cluster_ari_by_k,
    )
