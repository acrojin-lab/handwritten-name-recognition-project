"""Dashboard for handwritten-name pattern recognition."""

from __future__ import annotations

import hashlib
import io
import json
import os
from collections import Counter
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

from src.dataset import resolve_archive
from experiments.rf_25_search import ARTIFACT_PATH as RF_ARTIFACT_PATH, REPORT_PATH as RF_SEARCH_REPORT, data_signature
from experiments.rf_25_feature_search import ARTIFACT_PATH as RF_SPATIAL_PATH, REPORT_PATH as RF_SPATIAL_REPORT
from experiments.rf_25_features import combine_features, spatial_features, spatial_signature
from experiments.model_extensions import ARTIFACT as EXTENSION_ARTIFACT
from src.calibration import temperature_scale_probabilities
from src.evaluation import classification_metrics
from src.features import extract_feature_sets, uploaded_image_to_array
from src.handwriting_ocr import (
    load_handwriting_reader,
    match_name_to_labels,
    normalize_name_text,
    recognize_uploaded_word,
)
from src.models import TrainedClassifier, fit_interactive_classifier
from src.pipeline import ProjectRun
from src.project_cache import load_or_prepare_project
from src.sheet import annotate_sheet, split_sheet


st.set_page_config(page_title="Handwritten Name Recognition", page_icon="✍️", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=1)
def load_project(scaler_name: str) -> ProjectRun:
    return load_or_prepare_project(scaler_name=scaler_name)


@st.cache_resource(show_spinner=False)
def load_rf_artifact(path: str, modified_ns: int):
    return joblib.load(path)


@st.cache_resource(show_spinner="Loading pretrained handwriting OCR…")
def load_ocr_reader():
    return load_handwriting_reader()


def metrics_table(run: ProjectRun, *, split: str, classifiers=None, metrics_by_split=None) -> pd.DataFrame:
    if classifiers is None:
        classifiers = run.classifiers
    if metrics_by_split is None:
        metrics_by_split = run.classifier_test_metrics if split == "Final test" else run.classifier_metrics
    rows = []
    for name, trained in classifiers.items():
        metrics = metrics_by_split[name]
        rows.append(
            {
                "Model": name,
                "Features": trained.feature_name,
                "3-fold CV accuracy": trained.cv_mean,
                "CV std": trained.cv_std,
                f"{split} accuracy": metrics["accuracy"],
                "Macro precision": metrics["macro_precision"],
                "Macro recall": metrics["macro_recall"],
                "Macro F1": metrics["macro_f1"],
                "Best parameters": str(trained.best_params),
            }
        )
    return pd.DataFrame(rows).sort_values(f"{split} accuracy", ascending=False)


def elbow_suggestion(rows: list[dict[str, float | int]]) -> int:
    """Choose the candidate farthest from the endpoint line in normalized inertia space."""
    ordered = sorted(rows, key=lambda row: int(row["k"]))
    if len(ordered) <= 2:
        return int(ordered[0]["k"])
    x = np.asarray([float(row["k"]) for row in ordered])
    y = np.asarray([float(row["inertia"]) for row in ordered])
    x = (x - x.min()) / max(np.ptp(x), 1e-12)
    y = (y - y.min()) / max(np.ptp(y), 1e-12)
    x1, y1, x2, y2 = x[0], y[0], x[-1], y[-1]
    distances = np.abs((y2 - y1) * x - (x2 - x1) * y + x2 * y1 - y2 * x1)
    distances /= max(np.hypot(y2 - y1, x2 - x1), 1e-12)
    interior = np.arange(1, len(ordered) - 1)
    return int(ordered[int(interior[np.argmax(distances[interior])])]["k"])


def cluster_summary(y_true: np.ndarray, assignments: np.ndarray) -> pd.DataFrame:
    rows = []
    for cluster_id in sorted(np.unique(assignments)):
        members = y_true[assignments == cluster_id]
        counts = Counter(members.tolist())
        top = counts.most_common(3)
        rows.append(
            {
                "Cluster": int(cluster_id + 1),
                "Validation images": int(len(members)),
                "Most common known name": top[0][0] if top else "—",
                "Share of cluster": float(top[0][1] / len(members)) if top else 0.0,
                "Top known names": ", ".join(f"{name} ({count})" for name, count in top),
            }
        )
    return pd.DataFrame(rows)


def show_confusion_matrix(
    metrics_by_split: dict, class_names: list[str], *, model_name: str, split: str
) -> None:
    matrix = metrics_by_split[model_name]["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.set_title(f"{split} confusion matrix — {model_name}")
    ax.set_xlabel("Predicted name")
    ax.set_ylabel("True name")
    ax.set_xticks(range(len(class_names)), class_names, rotation=60, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


archive_path = resolve_archive()
st.title("Handwritten Name Recognition")
st.caption(
    "Handwritten name recognition · image preprocessing · KNN/SVM/Random Forest · "
    "K-means · n8n demo workflow"
)

if not archive_path.is_file():
    st.error(f"Dataset ZIP not found: {archive_path}")
    st.info("Download the CC0 Kaggle dataset and place its ZIP at the path shown in the README.")
    st.stop()

with st.sidebar:
    st.header("Preprocessing")
    scaler_name = st.selectbox(
        "Feature scaling",
        ["StandardScaler", "MinMaxScaler"],
        help="Used inside training pipelines for KNN, SVM, and K-means. Random Forest uses raw HOG features.",
    )
    st.caption("Changing the scaler retrains the cross-validated models. Scaling is fit on training folds only.")

with st.spinner("Loading data, comparing classifiers, and fitting K-means candidates…"):
    try:
        run = load_project(scaler_name)
    except Exception as exc:
        st.exception(exc)
        st.stop()

if st.session_state.get("experiment_scaler") != scaler_name:
    st.session_state["experiment_scaler"] = scaler_name
    st.session_state["interactive_models"] = {}

interactive_models = st.session_state["interactive_models"]
comparison_classifiers = dict(run.classifiers)
comparison_metrics = dict(run.classifier_metrics)
if RF_ARTIFACT_PATH.is_file() and RF_SEARCH_REPORT.is_file():
    search_report = json.loads(RF_SEARCH_REPORT.read_text(encoding="utf-8"))
    if search_report.get("improved_validation"):
        artifact = load_rf_artifact(str(RF_ARTIFACT_PATH), RF_ARTIFACT_PATH.stat().st_mtime_ns)
        if artifact["improved"] and artifact["signature"] == data_signature(run.dataset):
            selection = artifact["selection"]
            tuned_name = "Random Forest tuned (HOG 8x16)"
            comparison_classifiers[tuned_name] = TrainedClassifier(
                estimator=artifact["model"], feature_name="HOG (8x16)",
                best_params=selection["parameters"], cv_mean=selection["cv_accuracy"],
                cv_std=selection["cv_accuracy_std"],
            )
            comparison_metrics[tuned_name] = selection["validation_metrics"]
spatial_recipe = None
spatial_artifact = None
spatial_name = "Random Forest spatial (HOG)"
if RF_SPATIAL_PATH.is_file() and RF_SPATIAL_REPORT.is_file():
    spatial_report = json.loads(RF_SPATIAL_REPORT.read_text(encoding="utf-8"))
    if spatial_report.get("improved_validation"):
        spatial_artifact = load_rf_artifact(str(RF_SPATIAL_PATH), RF_SPATIAL_PATH.stat().st_mtime_ns)
        if spatial_artifact["improved"] and spatial_artifact["signature"] == spatial_signature(run.dataset):
            selection = spatial_artifact["selection"]
            spatial_recipe = selection["recipe"]
            comparison_classifiers[spatial_name] = TrainedClassifier(
                estimator=spatial_artifact["model"], feature_name=selection["name"],
                best_params={**spatial_report["parameters"], "feature_recipe": spatial_recipe},
                cv_mean=selection["cv_accuracy"], cv_std=selection["cv_accuracy_std"],
            )
            comparison_metrics[spatial_name] = selection["validation_metrics"]

rf_temperatures = {}
calibration_report_path = RF_SPATIAL_REPORT.with_name("rf_25_probability_calibration.json")
if calibration_report_path.is_file():
    calibration_report = json.loads(calibration_report_path.read_text(encoding="utf-8"))
    calibration_signatures = {
        "Random Forest (HOG 8x16)": data_signature(run.dataset),
        spatial_name: spatial_artifact["signature"] if spatial_artifact is not None else None,
    }
    for model_name, expected_signature in calibration_signatures.items():
        model_calibration = calibration_report.get("models", {}).get(model_name, {})
        if expected_signature and model_calibration.get("artifact_signature") == expected_signature:
            rf_temperatures[model_name] = float(model_calibration["temperature"])


def prediction_features(images: np.ndarray) -> dict[str, np.ndarray]:
    features = extract_feature_sets(images)
    if spatial_recipe is not None:
        features[selection_feature_name] = combine_features(
            features["HOG (8x16)"], spatial_features(images, spatial_recipe)
        )
    return features


selection_feature_name = comparison_classifiers[spatial_name].feature_name if spatial_recipe else None


def classifier_probabilities(
    model_name: str, trained: TrainedClassifier, feature_matrix: np.ndarray
) -> np.ndarray:
    probabilities = trained.estimator.predict_proba(feature_matrix)
    temperature = rf_temperatures.get(model_name)
    if temperature is not None:
        return temperature_scale_probabilities(probabilities, temperature)
    return probabilities


extension_artifact = None
if EXTENSION_ARTIFACT.is_file():
    candidate = load_rf_artifact(str(EXTENSION_ARTIFACT), EXTENSION_ARTIFACT.stat().st_mtime_ns)
    if candidate["signature"] == data_signature(run.dataset):
        extension_artifact = candidate
        for name, estimator in candidate["classifiers"].items():
            result = candidate["report"]["classifiers"][name]
            comparison_classifiers[name] = TrainedClassifier(
                estimator=estimator, feature_name="HOG (8x16)",
                best_params={"setting": result["setting"], "PCA": 120, "whiten": True},
                cv_mean=result["cv_accuracy"], cv_std=result["cv_std"],
            )
            comparison_metrics[name] = result["validation_metrics"]
available_classifiers = dict(comparison_classifiers)
validation_metrics = dict(comparison_metrics)
for name, (trained, metrics) in interactive_models.items():
    available_classifiers[name] = trained
    validation_metrics[name] = metrics

tab_preprocessing, tab_classification, tab_clustering, tab_predict, tab_sheet = st.tabs(
    ["Data / preprocessing", "Models / classification", "Clustering", "Predict / n8n", "Paper sheet"]
)

with tab_preprocessing:
    st.header("Preprocessing and data split")
    st.write(
        "The loader removes blank/invalid labels and the EMPTY placeholder, converts images to grayscale, "
        "then preserves aspect ratio while padding each image to a fixed size. The official Kaggle train, "
        "validation, and test partitions are kept separate."
    )

    total_images = len(run.dataset.y_train) + len(run.dataset.y_validation) + len(run.dataset.y_test)
    missing_pixels = sum(
        int(np.count_nonzero(~np.isfinite(images)))
        for images in (run.dataset.x_train, run.dataset.x_validation, run.dataset.x_test)
    )
    blank_labels = sum(
        int(np.count_nonzero(np.char.strip(labels) == ""))
        for labels in (run.dataset.y_train, run.dataset.y_validation, run.dataset.y_test)
    )
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Known name classes", len(run.dataset.class_names))
    p2.metric("Selected images", total_images)
    p3.metric("Missing image values", f"{missing_pixels:,}")
    p4.metric("Blank selected labels", blank_labels)

    st.subheader("Official split sizes")
    split_sizes = pd.DataFrame(
        {
            "Split": ["Training", "Validation", "Final test"],
            "Images": [len(run.dataset.y_train), len(run.dataset.y_validation), len(run.dataset.y_test)],
        }
    )
    split_sizes["Share"] = split_sizes["Images"] / max(total_images, 1)
    left, right = st.columns([1, 1.4])
    with left:
        st.dataframe(
            split_sizes.style.format({"Share": "{:.1%}"}),
            use_container_width=True,
            hide_index=True,
        )
    with right:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        bars = ax.bar(split_sizes["Split"], split_sizes["Images"], color=["#176B87", "#64CCC5", "#DAFFFB"])
        ax.set_ylabel("Number of images")
        ax.set_title("Training / validation / test split")
        ax.bar_label(bars, fmt="%d")
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

    st.subheader("Per-name sample counts")
    counts = pd.DataFrame(
        {
            "Name": run.dataset.class_names,
            "Available training": [run.dataset.train_counts[name] for name in run.dataset.class_names],
            "Used for training": [run.dataset.selected_train_counts[name] for name in run.dataset.class_names],
            "Used for validation": [run.dataset.selected_validation_counts[name] for name in run.dataset.class_names],
            "Used for final test": [run.dataset.selected_test_counts[name] for name in run.dataset.class_names],
        }
    )
    st.dataframe(counts, use_container_width=True, hide_index=True)
    st.subheader("Class balance")
    st.bar_chart(counts.set_index("Name")[["Used for training", "Used for validation", "Used for final test"]])
    st.subheader("Sample data rows")
    sample_rows = pd.DataFrame({
        "Name": run.dataset.y_train[:20],
        "Archive filename": run.dataset.train_filenames[:20],
    })
    st.dataframe(sample_rows, use_container_width=True, hide_index=True)

    with st.expander("Dataset handwriting examples"):
        st.caption("Actual labeled training images from the Kaggle dataset.")
        preview_name = st.selectbox("Preview name", ["One per name", *run.dataset.class_names])
        if preview_name == "One per name":
            preview_indices = [
                int(np.flatnonzero(run.dataset.y_train == name)[0]) for name in run.dataset.class_names
            ]
        else:
            matches = np.flatnonzero(run.dataset.y_train == preview_name)
            preview_indices = matches[np.linspace(0, len(matches) - 1, min(6, len(matches)), dtype=int)].tolist()
        preview_columns = st.columns(4)
        for position, index in enumerate(preview_indices):
            with preview_columns[position % 4]:
                st.image(
                    run.dataset.x_train[index],
                    caption=str(run.dataset.y_train[index]),
                    clamp=True,
                    use_container_width=True,
                )

    with st.expander("Before / after preprocessing preview", expanded=True):
        preview = st.file_uploader(
            "Upload an image to inspect the preprocessing step",
            type=["jpg", "jpeg", "png", "bmp"],
            key="preprocessing_preview",
        )
        if preview is not None:
            image_bytes = preview.getvalue()
            processed = uploaded_image_to_array(io.BytesIO(image_bytes))
            before, after = st.columns(2)
            with before:
                st.image(image_bytes, caption="Before: uploaded image", use_container_width=True)
            with after:
                st.image(
                    processed,
                    caption="After: grayscale, resize, and aspect-preserving padding",
                    clamp=True,
                    use_container_width=True,
                )
            st.caption(f"Model input shape: {processed.shape[1]} × {processed.shape[0]} pixels; pixel values scaled to [0, 1].")
        else:
            st.info("Upload a handwriting image to see the before / after view.")

    st.info(
        f"Active feature scaler: **{scaler_name}**. It is fitted inside each training fold for KNN and SVM. "
        "The Random Forest uses unscaled HOG because tree splits do not require feature standardization."
    )
    st.subheader("Feature extraction and dimensionality reduction")
    reduction_rows = []
    for model_name, trained in run.classifiers.items():
        reduction_rows.append(
            {
                "Model": model_name,
                "Feature representation": trained.feature_name,
                "Input feature count": int(run.train_features[trained.feature_name].shape[1]),
                "PCA components": trained.best_params.get("pca__n_components"),
            }
        )
    reduction_rows.append(
        {
            "Model": "K-means",
            "Feature representation": "HOG (8x16)",
            "Input feature count": int(run.train_features["HOG (8x16)"].shape[1]),
            "PCA components": 30,
        }
    )
    st.dataframe(pd.DataFrame(reduction_rows), use_container_width=True, hide_index=True)
    st.caption("PCA is fitted using training data only. The forest uses unscaled features.")

with tab_classification:
    st.header("Models and classification results")
    st.write(
        "KNN and SVM use scaled HOG features with PCA. The table shows training cross-validation "
        "and validation metrics for the 25-name dataset. Final-test results are reported separately."
    )
    validation_table = metrics_table(
        run, split="Validation", classifiers=comparison_classifiers, metrics_by_split=comparison_metrics
    )
    st.dataframe(validation_table.style.format(precision=3), use_container_width=True, hide_index=True)
    if "Random Forest tuned (HOG 8x16)" in comparison_classifiers or spatial_name in comparison_classifiers:
        st.caption("The additional forest was selected using training CV and validation. Its final-test score has not been measured.")

    st.subheader("KNN and SVM settings")
    knn_names = [name for name in run.classifiers if name.startswith("KNN")]
    svm_names = [name for name in run.classifiers if name.startswith("SVM")]
    required_cols = st.columns(2)
    for col, label, names in (
        (required_cols[0], "KNN", knn_names),
        (required_cols[1], "SVM", svm_names),
    ):
        best_name = max(names, key=lambda name: run.classifier_metrics[name]["accuracy"])
        trained = run.classifiers[best_name]
        with col:
            st.markdown(f"**Best validation {label}: {best_name}**")
            st.metric("Validation accuracy", f"{run.classifier_metrics[best_name]['accuracy']:.1%}")
            st.metric("3-fold CV accuracy", f"{trained.cv_mean:.1%} ± {trained.cv_std:.1%}")
            st.code(str(trained.best_params), language="python")

    st.subheader("Try classifier parameters")
    st.caption("Train a HOG experiment on the training split and compare it on validation. Each new run replaces the previous experiment for that classifier.")
    experiment_algorithm = st.selectbox("Experiment classifier", ["KNN", "SVM"])
    with st.form("classifier_experiment"):
        if experiment_algorithm == "KNN":
            neighbors = st.slider("Number of neighbors (k)", 1, 25, 5, 2)
            kernel, c_value = "rbf", 300.0
        else:
            neighbors = 5
            kernel = st.selectbox("SVM kernel", ["rbf", "linear"])
            c_value = st.number_input("SVM C", min_value=0.01, max_value=1000.0, value=300.0, step=0.1, format="%.2f")
        submitted = st.form_submit_button("Train and compare")
    if submitted:
        with st.spinner("Training the experiment and calculating cross-validation scores…"):
            trained = fit_interactive_classifier(
                run.train_features["HOG (8x16)"], run.dataset.y_train,
                algorithm=experiment_algorithm, scaler_name=scaler_name,
                neighbors=neighbors, kernel=kernel, c_value=float(c_value),
            )
            predictions = trained.estimator.predict(run.validation_features[trained.feature_name])
            metrics = classification_metrics(run.dataset.y_validation, predictions, run.dataset.class_names)
        name = f"Custom {experiment_algorithm} (HOG)"
        interactive_models[name] = (trained, metrics)
        st.session_state["interactive_models"] = interactive_models
        available_classifiers[name] = trained
        validation_metrics[name] = metrics

    if interactive_models:
        experiment_rows = [
            {
                "Model": name,
                "Parameters": str(trained.best_params),
                "Training CV accuracy": trained.cv_mean,
                "Validation accuracy": metrics["accuracy"],
                "Validation macro F1": metrics["macro_f1"],
            }
            for name, (trained, metrics) in interactive_models.items()
        ]
        st.dataframe(pd.DataFrame(experiment_rows).style.format(precision=3), use_container_width=True, hide_index=True)
    st.caption("SVM cross-validation scores use the base classifier. Validation predictions use calibrated probabilities.")

    with st.expander("Final test results — report only"):
        st.warning("Use validation/CV to choose a model. The final test split is reserved for the final report.")
        st.dataframe(metrics_table(run, split="Final test").style.format(precision=3), use_container_width=True, hide_index=True)

    st.subheader("Confusion matrix")
    matrix_model = st.selectbox(
        "Classifier",
        list(available_classifiers),
        index=list(available_classifiers).index(
            max(available_classifiers, key=lambda name: validation_metrics[name]["accuracy"])
        ),
        key="classification_matrix_model",
    )
    matrix_split = st.radio(
        "Split",
        ["Validation", "Final test (report only)"] if matrix_model in run.classifiers else ["Validation"],
        horizontal=True,
        key="classification_matrix_split",
    )
    if matrix_split.startswith("Final test"):
        st.warning("Do not use the final test matrix to choose parameters or models.")
        show_confusion_matrix(run.classifier_test_metrics, run.dataset.class_names, model_name=matrix_model, split="Final test")
    else:
        show_confusion_matrix(validation_metrics, run.dataset.class_names, model_name=matrix_model, split="Validation")


with tab_clustering:
    st.header("Clustering")
    methods = ["K-means", "Gaussian mixture"] if extension_artifact else ["K-means"]
    cluster_method = st.radio("Clustering model", methods, horizontal=True)
    if cluster_method == "K-means":
        st.write(
            "K-means candidates are fitted on training HOG features. Choose a suggestion method, inspect the "
            "inertia/silhouette curves, and review how the resulting clusters relate to known validation labels."
        )
        st.caption("The elbow suggestion is the k with the largest perpendicular distance from the line between the endpoint inertias.")
        search_rows = sorted(run.cluster_search, key=lambda row: int(row["k"]))
        silhouette_k = int(max(search_rows, key=lambda row: float(row["silhouette"]))["k"])
        elbow_k = elbow_suggestion(search_rows)
        method = st.radio(
            "Choose k using",
            ["Silhouette", "Elbow", "Manual"],
            horizontal=True,
            help="Silhouette and elbow suggestions use training features only. Manual selection uses a fitted candidate.",
        )
        if method == "Manual":
            selected_k = st.select_slider("Number of clusters (k)", options=[int(row["k"]) for row in search_rows])
        else:
            selected_k = silhouette_k if method == "Silhouette" else elbow_k
        selected_cluster_model = run.cluster_models[selected_k]
        selected_cluster_row = next(row for row in search_rows if int(row["k"]) == selected_k)
        km1, km2, km3, km4 = st.columns(4)
        km1.metric("Selected k", selected_k)
        km2.metric("Selection method", method)
        km3.metric("Training silhouette", f"{float(selected_cluster_row['silhouette']):.3f}")
        km4.metric("Validation ARI", f"{run.validation_cluster_ari_by_k[selected_k]:.3f}")

        curve_left, curve_right = st.columns(2)
        with curve_left:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ks = [int(row["k"]) for row in search_rows]
            inertia = [float(row["inertia"]) for row in search_rows]
            ax.plot(ks, inertia, marker="o")
            ax.axvline(selected_k, color="#D95F02", linestyle="--", label=f"Selected k={selected_k}")
            ax.set_xlabel("k")
            ax.set_ylabel("Inertia")
            ax.set_title("Elbow curve")
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
        with curve_right:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            silhouette = [float(row["silhouette"]) for row in search_rows]
            ax.plot(ks, silhouette, marker="o", color="#176B87")
            ax.axvline(selected_k, color="#D95F02", linestyle="--", label=f"Selected k={selected_k}")
            ax.set_xlabel("k")
            ax.set_ylabel("Silhouette score")
            ax.set_title("Silhouette by k")
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)

        st.subheader("Cluster plot")
        validation_cluster_space = run.cluster_transformer.transform(run.validation_features["HOG (8x16)"])
        variance_share = float(run.cluster_transformer.named_steps["pca"].explained_variance_ratio_[:2].sum())
        validation_assignments = selected_cluster_model.predict(validation_cluster_space)
        rng = np.random.default_rng(42)
        plot_limit = min(2400, len(validation_assignments))
        plot_indices = rng.choice(len(validation_assignments), size=plot_limit, replace=False)
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for cluster_id in sorted(np.unique(validation_assignments)):
            members = plot_indices[validation_assignments[plot_indices] == cluster_id]
            ax.scatter(
                validation_cluster_space[members, 0],
                validation_cluster_space[members, 1],
                s=18,
                alpha=0.55,
                label=f"Cluster {cluster_id + 1}",
            )
        ax.scatter(
            selected_cluster_model.cluster_centers_[:, 0],
            selected_cluster_model.cluster_centers_[:, 1],
            marker="X",
            s=150,
            c="black",
            label="Centres",
        )
        ax.set_xlabel("PCA component 1")
        ax.set_ylabel("PCA component 2")
        ax.set_title(f"Validation handwriting grouped by K-means (2D view, k={selected_k})")
        ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)
        st.caption(
            f"The plotted first two PCA components retain {variance_share:.1%} of variance in the 30-component "
            "clustering space. K-means itself used all 30 components."
        )

        st.subheader("What the clusters contain")
        st.caption("Names below are validation-label summaries for interpretation; they were not used to fit K-means or choose k.")
        st.dataframe(cluster_summary(run.dataset.y_validation, validation_assignments).style.format({"Share of cluster": "{:.1%}"}), use_container_width=True, hide_index=True)
        st.caption(
            f"Validation adjusted Rand score: {run.validation_cluster_ari_by_k[selected_k]:.3f}. "
            "A low ARI means visual handwriting clusters do not closely match name classes."
        )
        with st.expander("Final test clustering score — report only"):
            st.warning("The final test ARI is for reporting only and should not guide k selection.")
            st.metric("Final test adjusted Rand index", f"{run.test_cluster_ari_by_k[selected_k]:.3f}")
        st.dataframe(pd.DataFrame(search_rows), use_container_width=True, hide_index=True)

    else:
        from sklearn.metrics import adjusted_rand_score
        mixture_report = extension_artifact["report"]["gaussian_mixture"]
        selected_k = int(mixture_report["selected_k"])
        selected_cluster_model = extension_artifact["mixture"]
        validation_cluster_space = run.cluster_transformer.transform(run.validation_features["HOG (8x16)"])
        validation_assignments = selected_cluster_model.predict(validation_cluster_space)
        mixture_ari = adjusted_rand_score(run.dataset.y_validation, validation_assignments)
        st.write("Gaussian mixture uses diagonal covariance in the same 30-component PCA space as K-means.")
        st.caption("The number of components was selected using training-only silhouette scores.")
        g1, g2 = st.columns(2)
        g1.metric("Selected components", selected_k)
        g2.metric("Validation adjusted Rand index", f"{mixture_ari:.3f}")
        comparison = pd.DataFrame(mixture_report["candidates"]).rename(columns={"silhouette": "Gaussian mixture silhouette"})
        km_comparison = pd.DataFrame(mixture_report["kmeans_same_sample"]).rename(columns={"silhouette": "K-means silhouette"})
        st.subheader("Training silhouette comparison")
        st.dataframe(comparison.merge(km_comparison, on="k"), hide_index=True, use_container_width=True)
        st.subheader("Validation cluster plot")
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for cluster_id in sorted(np.unique(validation_assignments)):
            members = validation_assignments == cluster_id
            ax.scatter(validation_cluster_space[members, 0], validation_cluster_space[members, 1],
                       s=15, alpha=0.5, label=f"Cluster {cluster_id + 1}")
        ax.scatter(selected_cluster_model.means_[:, 0], selected_cluster_model.means_[:, 1],
                   marker="X", s=130, c="black", label="Means")
        ax.set_xlabel("PCA component 1")
        ax.set_ylabel("PCA component 2")
        ax.legend(ncol=3)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)
        st.dataframe(cluster_summary(run.dataset.y_validation, validation_assignments),
                     hide_index=True, use_container_width=True)
        st.caption("Known validation names are shown for interpretation only.")

with tab_predict:
    st.header("Predict and send a demo event to n8n")
    st.caption(f"Upload one cropped word image. The classifier selects among {len(run.dataset.class_names)} known dataset labels.")
    classifier_names = list(available_classifiers)
    best_validation_model = max(
        classifier_names,
        key=lambda name: validation_metrics[name]["accuracy"],
    )

    with st.expander("Try an official held-out test image", expanded=True):
        st.caption(
            "This image comes from the dataset's separate test split. The label is shown so you can check "
            "the prediction directly; use the split for evaluation, not for tuning the model."
        )
        if len(run.dataset.y_test) == 0:
            st.warning("No official test images were loaded.")
        else:
            if "dataset_test_index" not in st.session_state:
                st.session_state["dataset_test_index"] = int(
                    np.random.default_rng(42).integers(len(run.dataset.y_test))
                )
            if st.button("Choose another random test image", key="dataset_test_next"):
                previous_index = int(st.session_state["dataset_test_index"])
                next_index = int(np.random.default_rng().integers(len(run.dataset.y_test)))
                if len(run.dataset.y_test) > 1 and next_index == previous_index:
                    next_index = (next_index + 1) % len(run.dataset.y_test)
                st.session_state["dataset_test_index"] = next_index

            test_index = int(st.session_state["dataset_test_index"])
            true_name = str(run.dataset.y_test[test_index])
            test_model_name = st.selectbox(
                "Classifier for the test image",
                classifier_names,
                index=classifier_names.index(best_validation_model),
                key="dataset_test_model",
            )
            test_image = np.asarray(run.dataset.x_test[test_index], dtype=np.float32)
            if float(test_image.max()) > 1.0:
                test_image /= 255.0
            st.image(
                test_image,
                caption=f"Official test image · {run.dataset.test_filenames[test_index]}",
                clamp=True,
                use_container_width=True,
            )
            test_feature_sets = prediction_features(test_image[np.newaxis, ...])
            test_classifier = available_classifiers[test_model_name]
            test_probabilities = classifier_probabilities(
                test_model_name, test_classifier, test_feature_sets[test_classifier.feature_name]
            )[0]
            test_classes = list(test_classifier.estimator.classes_)
            test_top_indices = np.argsort(test_probabilities)[::-1][:5]
            test_prediction = test_classes[int(test_top_indices[0])]
            test_confidence = float(test_probabilities[int(test_top_indices[0])])
            truth_col, prediction_col, score_col = st.columns(3)
            truth_col.metric("Dataset label", true_name)
            prediction_col.metric("Predicted label", test_prediction)
            score_col.metric("Model score", f"{test_confidence:.1%}")
            if test_prediction == true_name:
                st.success("Correct prediction on this held-out test image.")
            else:
                st.error(f"Misclassified this image: the dataset label is {true_name}.")
            if test_model_name in rf_temperatures:
                st.caption(
                    "Random Forest scores are temperature-calibrated using validation data. "
                    "This adjusts confidence scores without changing the predicted class or accuracy."
                )
            st.dataframe(
                pd.DataFrame(
                    {
                        "Candidate name": [test_classes[int(i)] for i in test_top_indices],
                        "Model score": [float(test_probabilities[int(i)]) for i in test_top_indices],
                    }
                ).style.format({"Model score": "{:.1%}"}),
                use_container_width=True,
                hide_index=True,
            )

    uploaded = st.file_uploader(
        "Upload JPG, PNG, or another supported image",
        type=["jpg", "jpeg", "png", "bmp"],
        key="prediction_upload",
    )
    model_name = st.selectbox(
        "Classifier",
        classifier_names,
        index=classifier_names.index(best_validation_model),
        key="predict_model",
    )
    confidence_threshold = st.slider("n8n present/review threshold", 0.30, 0.95, 0.65, 0.05)
    webhook_url = st.text_input(
        "n8n production webhook URL",
        value=os.environ.get("N8N_WEBHOOK_URL", ""),
        placeholder="http://localhost:5678/webhook/attendance",
    )

    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        sample = uploaded_image_to_array(io.BytesIO(image_bytes))
        before, after = st.columns(2)
        with before:
            st.image(image_bytes, caption="Before preprocessing", use_container_width=True)
        with after:
            st.image(sample, caption="Model input after preprocessing", clamp=True, use_container_width=True)

        feature_name = available_classifiers[model_name].feature_name
        feature_sets = prediction_features(sample[np.newaxis, ...])
        sample_features = feature_sets[feature_name]
        estimator = available_classifiers[model_name].estimator
        probabilities = classifier_probabilities(
            model_name, available_classifiers[model_name], sample_features
        )[0]
        classes = list(estimator.classes_)
        top_indices = np.argsort(probabilities)[::-1][:5]
        predicted_name = classes[int(top_indices[0])]
        confidence = float(probabilities[int(top_indices[0])])

        hog_features = feature_sets["HOG (8x16)"]
        cluster_id = int(
            selected_cluster_model.predict(run.cluster_transformer.transform(hog_features))[0]
        )
        p1, p2, p3 = st.columns(3)
        p1.metric("Predicted class", predicted_name)
        score_label = "Calibrated model score" if model_name in rf_temperatures else "Model confidence"
        p2.metric(score_label, f"{confidence:.1%}")
        p3.metric(f"{cluster_method} cluster (k={selected_k})", f"Cluster {cluster_id + 1}")
        st.dataframe(
            pd.DataFrame(
                {
                    "Candidate name": [classes[int(i)] for i in top_indices],
                    "Model score": [float(probabilities[int(i)]) for i in top_indices],
                }
            ).style.format({"Model score": "{:.1%}"}),
            use_container_width=True,
            hide_index=True,
        )
        if model_name in rf_temperatures:
            st.caption(
                "The Random Forest score is temperature-calibrated on validation data. "
                "Calibration improves the score's average reliability; it does not change the predicted class or guarantee this prediction."
            )
        else:
            st.caption("Confidence is the model's estimated class probability, not a guarantee of correctness.")
        st.warning("Predictions use public-dataset labels; they are not a student roster or real attendance record.")

        st.subheader("Read the handwriting as text")
        st.caption(
            "This uses a pretrained handwriting OCR model to read the cropped word. "
            "It is separate from the 25-label classifiers and does not provide a calibrated probability."
        )
        image_key = hashlib.sha256(image_bytes).hexdigest()
        if st.button("Read with pretrained handwriting OCR", key="read_word_ocr"):
            with st.spinner("Reading the handwritten word…"):
                try:
                    cleaned_ocr_image, recognized_text = recognize_uploaded_word(
                        image_bytes, load_ocr_reader()
                    )
                    st.session_state["word_ocr_result"] = (
                        image_key, cleaned_ocr_image, recognized_text
                    )
                except ModuleNotFoundError as exc:
                    st.error(
                        "The optional OCR packages are missing. Install them with "
                        "`python -m pip install -r requirements-ocr.txt`. "
                        f"Missing package: {exc.name}."
                    )
                except Exception as exc:
                    st.error(f"Handwriting OCR could not read this image: {exc}")

        ocr_result = st.session_state.get("word_ocr_result")
        if ocr_result is not None and ocr_result[0] == image_key:
            _, cleaned_ocr_image, recognized_text = ocr_result
            ocr_match = next(
                (
                    name for name in run.dataset.class_names
                    if normalize_name_text(name) == normalize_name_text(recognized_text)
                ),
                None,
            )
            left, right = st.columns([1, 2])
            with left:
                st.image(cleaned_ocr_image, caption="OCR input after contrast adjustment", clamp=True)
            with right:
                st.metric("OCR text", recognized_text or "No text detected")
                if ocr_match is not None:
                    st.success(f"Exact text match to a dataset label: **{ocr_match}**. Check the image before accepting it.")
                else:
                    st.warning("No exact dataset-label match. Review the OCR text manually.")
            st.caption("The n8n demo button below sends the classifier result, not this OCR suggestion.")

        if st.button("Send demo prediction to n8n", disabled=not webhook_url):
            event = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "subject_id": f"DEMO-{predicted_name}",
                "confidence": confidence,
                "threshold": confidence_threshold,
                "model": model_name,
                "cluster": f"Cluster {cluster_id + 1}",
                "source": "handwritten-name-demo",
            }
            try:
                response = requests.post(webhook_url, json=event, timeout=10)
                response.raise_for_status()
                st.success("Demo prediction sent to n8n.")
            except requests.RequestException as exc:
                st.error(f"Could not reach n8n: {exc}")
    else:
        st.info("Upload one cropped handwritten word to show its predicted class, confidence, cluster, and preprocessing view.")

    st.info(
        f"The prediction uses **{cluster_method}**, with **k={selected_k}** from the Clustering tab. "
        f"This project currently recognizes only its {len(run.dataset.class_names)} fixed name classes."
    )

with tab_sheet:
    st.header("Read a handwritten paper sheet")
    st.write("Upload a clear photo or scan with one handwritten name per line. The line detector filters short notebook rules before reading the names.")
    st.warning(
        "Check every transcribed line and suggested name before using it for attendance."
    )
    sheet_upload = st.file_uploader("Upload a paper photo or scan", type=["jpg", "jpeg", "png", "bmp"], key="sheet_upload")
    sheet_method = st.radio(
        "Recognition method",
        ["Pretrained OCR", "25-name classifier"],
        horizontal=True,
        key="sheet_method",
        help="Pretrained OCR reads the handwriting as text. The classifier chooses one of the 25 dataset labels.",
    )
    sheet_model = None
    if sheet_method == "25-name classifier":
        sheet_model = st.selectbox(
            "Sheet classifier", list(available_classifiers),
            index=list(available_classifiers).index(max(available_classifiers, key=lambda name: validation_metrics[name]["accuracy"])),
            key="sheet_model",
        )
    gap_percent = st.slider(
        "Line gap tolerance (% of shorter page side)", 0.3, 2.0, 0.8, 0.1,
        help="Increase if parts of one name are split. Decrease if neighboring lines merge.",
    )
    sheet_threshold = 0.65
    if sheet_method == "25-name classifier":
        sheet_threshold = st.slider("Flag suggestions below this score", 0.30, 0.95, 0.65, 0.05, key="sheet_threshold")
    if sheet_upload is not None:
        sheet_bytes = sheet_upload.getvalue()
        sheet_estimator = available_classifiers[sheet_model] if sheet_model else None
        sheet_key = (
            hashlib.sha256(sheet_bytes).hexdigest(), sheet_method, sheet_model,
            id(sheet_estimator.estimator) if sheet_estimator else None,
            gap_percent, cluster_method, selected_k, tuple(sorted(rf_temperatures.items())),
        )
        if st.button("Read sheet"):
            spinner_text = (
                "Detecting lines and reading the handwriting…"
                if sheet_method == "Pretrained OCR"
                else "Detecting lines and classifying handwriting…"
            )
            with st.spinner(spinner_text):
                try:
                    page, lines = split_sheet(io.BytesIO(sheet_bytes), gap_fraction=gap_percent / 100)
                    if not lines:
                        st.session_state.pop("sheet_result", None)
                        st.warning("No lines were detected. Try a clearer, straighter image.")
                    elif sheet_method == "Pretrained OCR":
                        reader = load_ocr_reader()
                        ocr_rows = []
                        for line in lines:
                            crop_bytes = io.BytesIO()
                            line.crop.save(crop_bytes, format="PNG")
                            _, recognized_text = recognize_uploaded_word(crop_bytes.getvalue(), reader)
                            suggested_name, match_status = match_name_to_labels(
                                recognized_text, run.dataset.class_names
                            )
                            ocr_rows.append({
                                "OCR text": recognized_text,
                                "Suggested name": suggested_name or "",
                                "Match status": match_status,
                            })
                        st.session_state["sheet_result"] = (
                            sheet_key, page, lines, "ocr", ocr_rows
                        )
                    else:
                        features = prediction_features(np.stack([line.model_input for line in lines]))
                        probabilities = classifier_probabilities(
                            sheet_model, sheet_estimator, features[sheet_estimator.feature_name]
                        )
                        clusters = selected_cluster_model.predict(run.cluster_transformer.transform(features["HOG (8x16)"])) + 1
                        st.session_state["sheet_result"] = (
                            sheet_key, page, lines, "classifier", probabilities,
                            sheet_estimator.estimator.classes_, clusters,
                        )
                except ModuleNotFoundError as exc:
                    st.session_state.pop("sheet_result", None)
                    st.error(
                        "Pretrained OCR packages are missing. Install them with "
                        "`python -m pip install -r requirements-ocr.txt`. "
                        f"Missing package: {exc.name}."
                    )
                except (OSError, ValueError) as exc:
                    st.session_state.pop("sheet_result", None)
                    st.error(f"Could not read the sheet: {exc}")
        result = st.session_state.get("sheet_result")
        if result is not None and result[0] == sheet_key:
            _, page, lines, result_type, *details = result
            st.image(annotate_sheet(page, lines), caption="Detected lines", use_container_width=True)
            if result_type == "ocr":
                ocr_rows = details[0]
                results_table = pd.DataFrame({
                    "Line": np.arange(1, len(lines) + 1),
                    **{key: [row[key] for row in ocr_rows] for key in ("OCR text", "Suggested name", "Match status")},
                })
                st.dataframe(results_table, use_container_width=True, hide_index=True)
                st.caption(
                    "Exact matches are normalized for capitalization and punctuation. "
                    "One-character suggestions are marked for review; OCR does not provide a calibrated confidence score."
                )
            else:
                probabilities, classes, clusters = details
                best_indices = np.argmax(probabilities, axis=1)
                scores = probabilities[np.arange(len(lines)), best_indices]
                results_table = pd.DataFrame({
                    "Line": np.arange(1, len(lines) + 1),
                    "Suggested name": classes[best_indices],
                    "Model score": scores,
                    "Cluster": clusters,
                    "Review flag": ["Low score" if score < sheet_threshold else "Check name" for score in scores],
                })
                st.dataframe(results_table.style.format({"Model score": "{:.1%}"}), use_container_width=True, hide_index=True)
            line_number = st.selectbox("Inspect a detected line", list(range(1, len(lines) + 1)))
            st.image(lines[line_number - 1].crop, caption=f"Cleaned crop for line {line_number}", use_container_width=True)
            if result_type == "ocr":
                selected_ocr = ocr_rows[line_number - 1]
                st.write(f"OCR text: **{selected_ocr['OCR text'] or 'No text detected'}**")
                st.write(f"Suggested dataset name: **{selected_ocr['Suggested name'] or 'No match'}**")
                st.write(f"Match status: {selected_ocr['Match status']}")
            else:
                top = np.argsort(probabilities[line_number - 1])[::-1][:3]
                st.dataframe(pd.DataFrame({
                    "Candidate": classes[top], "Model score": probabilities[line_number - 1, top],
                }).style.format({"Model score": "{:.1%}"}), use_container_width=True, hide_index=True)
        else:
            st.info("Select Read sheet to detect and classify the lines.")
    else:
        st.session_state.pop("sheet_result", None)
