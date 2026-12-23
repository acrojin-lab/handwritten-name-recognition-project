"""Pixel and HOG feature extraction for handwritten name images."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog

from src.dataset import IMAGE_SIZE


def flatten_images(images: np.ndarray) -> np.ndarray:
    """Flatten normalized (N, H, W) images into pixel feature vectors."""
    flat = images.reshape(len(images), -1).astype(np.float32, copy=False)
    return flat / 255.0 if images.dtype == np.uint8 else flat


def hog_feature_matrix(
    images: np.ndarray,
    *,
    pixels_per_cell: tuple[int, int] = (8, 8),
    orientations: int = 9,
) -> np.ndarray:
    """Extract HOG descriptors with a selectable cell scale."""
    if images.ndim != 3:
        raise ValueError(f"Expected image array with shape (N, H, W), got {images.shape}.")
    return np.asarray(
        [
            hog(
                image.astype(np.float32) / 255.0 if image.dtype == np.uint8 else image,
                orientations=orientations,
                pixels_per_cell=pixels_per_cell,
                cells_per_block=(2, 2),
                block_norm="L2-Hys",
                feature_vector=True,
            )
            for image in images
        ],
        dtype=np.float32,
    )


def zoning_feature_matrix(images: np.ndarray, *, grid: tuple[int, int] = (8, 32)) -> np.ndarray:
    """Summarize ink density in a coarse row/column grid (zoning features)."""
    if images.ndim != 3:
        raise ValueError(f"Expected image array with shape (N, H, W), got {images.shape}.")
    rows, columns = grid
    height, width = images.shape[1:]
    if height % rows or width % columns:
        raise ValueError(f"Image dimensions {(height, width)} must divide evenly into grid {grid}.")
    cell_height, cell_width = height // rows, width // columns
    ink = 1.0 - images
    zones = ink.reshape(len(images), rows, cell_height, columns, cell_width).mean(axis=(2, 4))
    return zones.reshape(len(images), -1).astype(np.float32, copy=False)


def hog_zoning_feature_matrix(
    images: np.ndarray,
    *,
    pixels_per_cell: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Concatenate local HOG edges with coarse global ink-density zones."""
    hog_features = hog_feature_matrix(images, pixels_per_cell=pixels_per_cell)
    zoning_features = zoning_feature_matrix(images)
    return np.concatenate((hog_features, zoning_features), axis=1)


def extract_feature_sets(images: np.ndarray, *, include_pixels: bool = True) -> dict[str, np.ndarray]:
    """Return HOG and, when requested, the larger raw pixel representation."""
    features = {}
    if include_pixels:
        features["Pixels"] = flatten_images(images)
    features["HOG (8x16)"] = hog_feature_matrix(images, pixels_per_cell=(8, 16))
    return features


def uploaded_image_to_array(image_source) -> np.ndarray:
    """Resize an uploaded image using the training-time aspect-ratio padding."""
    with Image.open(image_source) as source:
        image = ImageOps.pad(
            source.convert("L"),
            IMAGE_SIZE,
            method=Image.Resampling.LANCZOS,
            color=255,
            centering=(0.5, 0.5),
        )
        return np.asarray(image, dtype=np.float32) / 255.0
