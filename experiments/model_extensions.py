"""Compare additional classifiers and Gaussian mixtures on training data."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.rf_25_search import data_signature
from src.evaluation import classification_metrics
from src.project_cache import load_or_prepare_project

ARTIFACT = ROOT / "models" / "model_extensions.joblib"
REPORT = ROOT / "reports" / "model_extensions.json"


def classifiers():
    return {
        "Logistic regression": {
            f"C={c}": LogisticRegression(C=c, max_iter=1000, random_state=42)
            for c in (0.1, 1.0, 10.0)
        },
        "Decision tree": {
            f"depth={depth}": DecisionTreeClassifier(max_depth=depth, min_samples_leaf=2, random_state=42)
            for depth in (20, 40, None)
        },
    }


def main() -> None:
    print("Loading the existing project run and training HOG features...", flush=True)
    run = load_or_prepare_project()
    x, xv = run.train_features["HOG (8x16)"], run.validation_features["HOG (8x16)"]
    y, yv = run.dataset.y_train, run.dataset.y_validation
    names = run.dataset.class_names
    candidates = classifiers()
    scores = {(family, setting): [] for family, options in candidates.items() for setting in options}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    with threadpool_limits(limits=4):
        for fold, (train, valid) in enumerate(cv.split(x, y), 1):
            print(f"Fitting fold {fold}/3 preprocessing and classifiers...", flush=True)
            scale = StandardScaler().fit(x[train])
            pca = PCA(n_components=120, svd_solver="randomized", whiten=True, random_state=42)
            a = pca.fit_transform(scale.transform(x[train]))
            b = pca.transform(scale.transform(x[valid]))
            from sklearn.base import clone
            for family, options in candidates.items():
                for setting, estimator in options.items():
                    pred = clone(estimator).fit(a, y[train]).predict(b)
                    scores[family, setting].append(float(accuracy_score(y[valid], pred)))
            del a, b, scale, pca

        print("Fitting final preprocessing and selected classifiers...", flush=True)
        scale = StandardScaler().fit(x)
        pca = PCA(n_components=120, svd_solver="randomized", whiten=True, random_state=42)
        a = pca.fit_transform(scale.transform(x))
        b = pca.transform(scale.transform(xv))
        models, results = {}, {}
        for family, options in candidates.items():
            setting = max(options, key=lambda key: np.mean(scores[family, key]))
            estimator = options[setting].fit(a, y)
            model = Pipeline([("scale", scale), ("pca", pca), ("classifier", estimator)])
            metrics = classification_metrics(yv, model.predict(xv), names)
            models[family] = model
            results[family] = {
                "setting": setting, "cv_accuracy": float(np.mean(scores[family, setting])),
                "cv_std": float(np.std(scores[family, setting])), "validation_metrics": metrics,
                "candidates": {key: scores[family, key] for key in options},
            }
            print(f"{family}: validation {metrics['accuracy']:.2%}", flush=True)
        del a, b

        print("Comparing Gaussian mixtures in the existing clustering space...", flush=True)
        z = run.cluster_transformer.transform(x)
        zv = run.cluster_transformer.transform(xv)
        rng = np.random.default_rng(42)
        sample = rng.choice(len(z), min(1000, len(z)), replace=False)
        mixture_rows, mixtures = [], {}
        for k in (2, 3, 5, 8):
            model = GaussianMixture(n_components=k, covariance_type="diag", n_init=2,
                                    max_iter=150, reg_covar=1e-4, random_state=42).fit(z)
            labels = model.predict(z[sample])
            silhouette = float(silhouette_score(z[sample], labels)) if len(np.unique(labels)) > 1 else -1.0
            mixture_rows.append({"k": k, "silhouette": silhouette, "converged": bool(model.converged_)})
            mixtures[k] = model
        best_k = max(mixture_rows, key=lambda row: row["silhouette"])["k"]
        from sklearn.metrics import adjusted_rand_score
        from src.evaluation import clustering_metrics
        mixture = mixtures[best_k]
        mixture_ari = float(adjusted_rand_score(yv, mixture.predict(zv)))
        km_rows = []
        for k in (2, 3, 5, 8):
            labels = run.cluster_models[k].predict(z[sample])
            km_rows.append({"k": k, "silhouette": float(silhouette_score(z[sample], labels))})

    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "Training-only 3-fold CV for classifier settings; validation for comparison. Mixture k selected by training silhouette on 1,000 rows.",
        "classifiers": results,
        "gaussian_mixture": {"selected_k": best_k, "candidates": mixture_rows,
                             "validation_ari": mixture_ari, "kmeans_same_sample": km_rows},
        "limitations": "Official test not used for these comparisons. Writer IDs unavailable.",
    }
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"signature": data_signature(run.dataset), "classifiers": models,
                 "mixture": mixture, "report": report}, ARTIFACT, compress=1)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {REPORT}; Gaussian mixture selected k={best_k}.", flush=True)


if __name__ == "__main__":
    main()
