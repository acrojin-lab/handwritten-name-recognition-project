"""Evaluate the name classifiers and write a JSON metrics report."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.project_cache import load_or_prepare_project


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", type=int, default=25)
    parser.add_argument("--train-per-class", type=int, default=900)
    parser.add_argument("--include-pixels", action="store_true", help="Also train the memory-intensive raw pixel comparison")
    args = parser.parse_args()
    suffix = "_pixels" if args.include_pixels else ""
    report_path = PROJECT_ROOT / "reports" / f"kaggle_names_{args.classes}_names_{args.train_per_class}{suffix}.json"
    run = load_or_prepare_project(
        num_classes=args.classes, train_per_class=args.train_per_class, include_pixels=args.include_pixels,
    )
    dataset = run.dataset
    report = {
        "dataset": "Kaggle Handwriting Recognition",
        "dataset_url": "https://www.kaggle.com/datasets/landlord/handwriting-recognition",
        "license": "CC0: Public Domain (Kaggle dataset metadata)",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "official_training_split": "written_name_train_v2.csv",
            "tuning_split": "written_name_validation_v2.csv",
            "final_test_split": "written_name_test_v2.csv; not used for vocabulary or model selection",
            "vocabulary_selection": "Most frequent valid labels selected from training labels only; EMPTY removed.",
            "sample_cap_per_class": {"train": args.train_per_class, "validation": 200, "test": 200},
            "cross_validation": "3-fold stratified CV on training samples only",
            "writer_identity_available": False,
        },
        "class_names": dataset.class_names,
        "full_class_counts": {
            "train": dataset.train_counts,
            "validation": dataset.validation_counts,
            "test": dataset.test_counts,
        },
        "sampled_class_counts": {
            "train": dataset.selected_train_counts,
            "validation": dataset.selected_validation_counts,
            "test": dataset.selected_test_counts,
        },
        "sample_counts": {
            "train": int(len(dataset.y_train)),
            "validation": int(len(dataset.y_validation)),
            "test": int(len(dataset.y_test)),
        },
        "classifiers": {
            name: {
                "feature_representation": trained.feature_name,
                "best_parameters": trained.best_params,
                "cross_validation_accuracy_mean": trained.cv_mean,
                "cross_validation_accuracy_std": trained.cv_std,
                "validation_metrics_for_model_selection": run.classifier_metrics[name],
                "final_test_metrics": run.classifier_test_metrics[name],
            }
            for name, trained in run.classifiers.items()
        },
        "kmeans": {
            "feature_representation": "HOG + StandardScaler + PCA",
            "selected_k": run.selected_k,
            "training_silhouette": run.selected_silhouette,
            "validation_adjusted_rand_index_for_model_selection": run.validation_cluster_ari,
            "final_test_adjusted_rand_index": run.test_cluster_ari,
            "test_note": "K is selected without using test labels; test ARI is a final evaluation.",
            "search": run.cluster_search,
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Wrote report: {report_path}")
    print(
        f"Classes: {len(dataset.class_names)} | train={len(dataset.y_train)} | "
        f"validation={len(dataset.y_validation)} | test={len(dataset.y_test)}"
    )
    for name, metrics in run.classifier_metrics.items():
        trained = run.classifiers[name]
        print(
            f"{name}: CV={trained.cv_mean:.3f} ± {trained.cv_std:.3f}; "
            f"validation accuracy={metrics['accuracy']:.3f}; "
            f"test accuracy={run.classifier_test_metrics[name]['accuracy']:.3f}; "
            f"test macro F1={run.classifier_test_metrics[name]['macro_f1']:.3f}"
        )
    print(
        f"K-means: k={run.selected_k}; training silhouette={run.selected_silhouette:.3f}; "
        f"validation ARI={run.validation_cluster_ari:.3f}; final test ARI={run.test_cluster_ari:.3f}"
    )


if __name__ == "__main__":
    main()
