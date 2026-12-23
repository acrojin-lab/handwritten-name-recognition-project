"""Spatial ink features for the 25-name Random Forest experiment."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from experiments.rf_25_search import data_signature


def spatial_features(images: np.ndarray, recipe: str) -> np.ndarray:
    """Summarize ink in a grid and optionally along both image axes."""
    if recipe not in {"zones", "zones_profiles"}:
        raise ValueError(f"Unknown spatial feature recipe {recipe}")
    parts = []
    for start in range(0, len(images), 128):
        batch = images[start:start + 128].astype(np.float32)
        if images.dtype == np.uint8:
            batch /= 255.0
        ink = 1.0 - batch
        zones = ink.reshape(len(ink), 8, 8, 32, 8).mean(axis=(2, 4))
        features = [zones.reshape(len(ink), -1)]
        if recipe == "zones_profiles":
            features.extend([ink.mean(axis=2), ink.mean(axis=1)])
        parts.append(np.concatenate(features, axis=1))
    return np.concatenate(parts, axis=0)


def combine_features(hog: np.ndarray, spatial: np.ndarray) -> np.ndarray:
    return np.concatenate((hog, spatial), axis=1).astype(np.float32, copy=False)


def spatial_signature(dataset) -> str:
    digest = hashlib.sha256(data_signature(dataset).encode())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()
