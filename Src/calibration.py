"""Probability calibration helpers for fitted classifiers."""

from __future__ import annotations

import numpy as np


def temperature_scale_probabilities(
    probabilities: np.ndarray, temperature: float
) -> np.ndarray:
    """Sharpen or soften class probabilities without changing their ranking."""
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"Expected a 2D probability matrix, got shape {values.shape}.")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be a finite positive number.")

    logits = np.log(np.clip(values, 1e-12, 1.0)) / float(temperature)
    logits -= logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    scaled /= scaled.sum(axis=1, keepdims=True)
    return scaled.astype(np.float32, copy=False)
