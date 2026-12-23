"""Separate horizontal lines of handwriting from a paper image."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage
from skimage.filters import threshold_sauvola

from src.dataset import IMAGE_SIZE


@dataclass
class SheetLine:
    box: tuple[int, int, int, int]
    crop: Image.Image
    model_input: np.ndarray


def split_sheet(image_source, *, gap_fraction: float = 0.008) -> tuple[Image.Image, list[SheetLine]]:
    """Return line crops in reading order for a straight, one-name-per-line sheet."""
    with Image.open(image_source) as source:
        page = ImageOps.exif_transpose(source).convert("RGB")
    page.thumbnail((2000, 2000), Image.Resampling.LANCZOS)
    gray = np.asarray(ImageOps.grayscale(page))
    height, width = gray.shape
    if min(height, width) < 64:
        raise ValueError("The sheet image is too small. Upload a clearer, larger image.")

    window = min(41, (min(height, width) - 1) | 1)
    threshold = threshold_sauvola(gray, window_size=window, k=0.18, r=128)
    ink = gray < threshold
    # Remove long notebook rules and page borders before finding text rows.
    def remove_lengthwise_rule(mask: np.ndarray, length: int, axis: int) -> np.ndarray:
        size = max(41, int(length * 0.55) | 1)
        eroded = ndimage.minimum_filter1d(mask.astype(np.uint8), size=size, axis=axis, mode="constant", cval=0)
        return ndimage.maximum_filter1d(eroded, size=size, axis=axis, mode="constant", cval=0).astype(bool)

    horizontal = remove_lengthwise_rule(ink, width, axis=1)
    vertical = remove_lengthwise_rule(ink, height, axis=0)
    ink &= ~(horizontal | vertical)
    border = max(1, round(min(height, width) * 0.008))
    ink[:border] = ink[-border:] = False
    ink[:, :border] = ink[:, -border:] = False

    labels, count = ndimage.label(ink, structure=np.ones((3, 3), dtype=bool))
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    keep = areas >= max(3, round(height * width * 0.000002))
    keep[0] = False
    ink = keep[labels]
    active_rows = np.flatnonzero(ink.sum(axis=1) >= max(2, round(width * 0.0015)))
    if not len(active_rows):
        return page, []

    max_gap = max(3, round(min(height, width) * gap_fraction))
    groups = np.split(active_rows, np.flatnonzero(np.diff(active_rows) > max_gap + 1) + 1)
    lines = []
    for group in groups:
        top, bottom = int(group[0]), int(group[-1]) + 1
        if bottom - top < max(6, round(height * 0.006)):
            continue
        region = ink[top:bottom]
        ys, xs = np.nonzero(region)
        if len(xs) < max(15, round(height * width * 0.000008)):
            continue
        group_height = bottom - top
        group_width = int(xs.max()) - int(xs.min()) + 1
        # Ruled-paper lines can survive adaptive thresholding as thin, full-width
        # bands. Keep short marks when they are narrow, but discard short bands
        # that span most of the page; the handwriting groups are much taller.
        if group_width >= width * 0.70 and group_height < max(12, round(height * 0.035)):
            continue
        left, right = int(xs.min()), int(xs.max()) + 1
        if right - left < 8:
            continue
        margin = max(3, round((bottom - top) * 0.12))
        x1, y1 = max(0, left - margin), max(0, top - margin)
        x2, y2 = min(width, right + margin), min(height, bottom + margin)
        local_ink = ink[y1:y2, x1:x2]
        local_gray = gray[y1:y2, x1:x2]
        cleaned = np.where(local_ink, np.minimum(local_gray, 170), 255).astype(np.uint8)
        crop = Image.fromarray(cleaned)
        model_image = ImageOps.pad(crop, IMAGE_SIZE, method=Image.Resampling.LANCZOS, color=255)
        model_input = np.asarray(model_image, dtype=np.float32) / 255.0
        lines.append(SheetLine((x1, y1, x2, y2), crop, model_input))
    if len(lines) > 40:
        raise ValueError("More than 40 lines were detected. Crop the page or adjust the line gap.")
    return page, lines


def annotate_sheet(page: Image.Image, lines: list[SheetLine]) -> Image.Image:
    """Draw line numbers and boxes on a copy of the page."""
    marked = page.copy()
    draw = ImageDraw.Draw(marked)
    thickness = max(2, round(min(page.size) / 450))
    for index, line in enumerate(lines, start=1):
        x1, y1, x2, y2 = line.box
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline="#087E8B", width=thickness)
        draw.text((x1 + 2, y1 + 2), str(index), fill="#C2410C", stroke_width=1, stroke_fill="white")
    return marked
