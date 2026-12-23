"""Small training-only CV search and fold-safe augmentation check for Random Forest."""

from __future__ import annotations

import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import load_name_dataset
from src.evaluation import classification_metrics
from src.features import hog_feature_matrix


REPORT_PATH = PROJECT_ROOT / "reports" / "rf_targeted_options.json"
ROTATION_DEGREES = 1.5


def forest(**overrides):
    params = {
        "n_estimators": 200,
        "max_features": "sqrt",
        "min_samples_leaf": 2,
        "class_weight": "balanced_subsample",
        "n_jobs": 1,
        "random_state": 42,
    }
    params.update(overrides)
    return RandomForestClassifier(**params)


def rotate_hog_features(images):
    features = None
    batch_size = 96
    for start in range(0, len(images), batch_size):
        batch = []
        for index in range(start, min(start + batch_size, len(images))):
            image = Image.fromarray(np.rint(images[index] * 255).astype(np.uint8), mode="L")
            angle = ROTATION_DEGREES if index % 2 == 0 else -ROTATION_DEGREES
            image = image.rotate(
                angle,
                resample=Image.Resampling.BICUBIC,
                expand=False,
                fillcolor=255,
            )
            batch.append(np.asarray(image, dtype=np.float32) / 255.0)
        batch_features = hog_feature_matrix(np.asarray(batch), pixels_per_cell=(8, 16))
        if features is None:
            features = np.empty((len(images), batch_features.shape[1]), dtype=np.float32)
        features[start : start + len(batch_features)] = batch_features
    return features


def main() -> None:
    print("Loading 600 training and validation examples/name; official test is not loaded...", flush=True)
    dataset = load_name_dataset(
        train_per_class=600,
        validation_per_class=200,
        load_test=False,
        seed=42,
    )
    x_train_images, x_validation_images = dataset.x_train, dataset.x_validation
    y_train, y_validation, class_names = dataset.y_train, dataset.y_validation, dataset.class_names
    print("Extracting HOG features...", flush=True)
    x_train = hog_feature_matrix(x_train_images, pixels_per_cell=(8, 16))
    x_validation = hog_feature_matrix(x_validation_images, pixels_per_cell=(8, 16))
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    configs = {
        "Current RF": {},
        "More trees (300)": {"n_estimators": 300},
        "Fewer candidate features (0.15)": {"max_features": 0.15},
        "Smaller leaves (1)": {"min_samples_leaf": 1},
    }
    results = {}
    for name, params in configs.items():
        print(f"Training CV and validation: {name}", flush=True)
        model = forest(**params)
        scores = cross_val_score(model, x_train, y_train, scoring="accuracy", cv=cv, n_jobs=1)
        model.fit(x_train, y_train)
        metrics = classification_metrics(y_validation, model.predict(x_validation), class_names)
        results[name] = {
            "parameters": {
                "n_estimators": model.n_estimators,
                "max_features": model.max_features,
                "min_samples_leaf": model.min_samples_leaf,
                "class_weight": model.class_weight,
            },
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

    print("Creating ±1.5° rotations and evaluating with fold-safe CV...", flush=True)
    x_augmented = rotate_hog_features(x_train_images)
    augmented_scores = []
    for fold, (train_indices, held_indices) in enumerate(cv.split(x_train, y_train), start=1):
        train_x = np.concatenate([x_train[train_indices], x_augmented[train_indices]], axis=0)
        train_y = np.concatenate([y_train[train_indices], y_train[train_indices]], axis=0)
        model = forest()
        model.fit(train_x, train_y)
        prediction = model.predict(x_train[held_indices])
        score = float(accuracy_score(y_train[held_indices], prediction))
        augmented_scores.append(score)
        print(f"  augmented fold {fold}: {score:.3f}", flush=True)
        del model, train_x, train_y, prediction
        gc.collect()

    train_augmented = np.concatenate([x_train, x_augmented], axis=0)
    labels_augmented = np.concatenate([y_train, y_train], axis=0)
    augmented_model = forest().fit(train_augmented, labels_augmented)
    augmented_validation_metrics = classification_metrics(
        y_validation, augmented_model.predict(x_validation), class_names
    )
    results["Fold-safe mild rotation augmentation"] = {
        "parameters": {
            "augmentation": f"one ±{ROTATION_DEGREES}° rotation per training image",
            "forest": "current 200-tree settings",
        },
        "cross_validation_accuracy_mean": float(np.mean(augmented_scores)),
        "cross_validation_accuracy_std": float(np.std(augmented_scores)),
        "validation_metrics": augmented_validation_metrics,
        "note": "Each fold's augmented images are used only with that fold's training samples.",
    }
    print(
        f"  augmented CV={np.mean(augmented_scores):.3f} ± {np.std(augmented_scores):.3f}; "
        f"validation accuracy={augmented_validation_metrics['accuracy']:.3f}; "
        f"macro F1={augmented_validation_metrics['macro_f1']:.3f}",
        flush=True,
    )

    report = {
        "dataset": "Kaggle Handwriting Recognition",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "training_split": "Official training CSV, 600 nested examples per name.",
            "validation_split": "Official validation CSV, up to 200 examples per name.",
            "official_test_split_loaded": False,
            "model_selection": "3-fold stratified CV on training rows; validation metrics reported separately.",
            "augmentation_leakage_control": "Generated augmentations enter only the CV training fold; validation folds and validation set contain originals only.",
            "writer_ids_available": False,
        },
        "class_names": class_names,
        "sample_counts": {"train": int(len(y_train)), "validation": int(len(y_validation))},
        "models": results,
        "ranked_by_validation_accuracy": sorted(
            results,
            key=lambda model_name: results[model_name]["validation_metrics"]["accuracy"],
            reverse=True,
        ),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report to {REPORT_PATH}", flush=True)
    del x_validation_images, dataset, augmented_model, train_augmented, labels_augmented


if __name__ == "__main__":
    main()
