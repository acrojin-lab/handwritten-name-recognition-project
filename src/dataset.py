"""Kaggle handwritten-name archive loading and balanced, reproducible sampling."""

from __future__ import annotations

import csv
import io
import os
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = PROJECT_ROOT / "data" / "raw" / "english_names" / "kaggle_handwriting_recognition.zip"
IMAGE_SIZE = (256, 64)  # width, height; preserve the word's aspect ratio and pad to white
_NAME_PATTERN = re.compile(r"[A-Z]+(?:[ '-][A-Z]+)*\Z")
_PLACEHOLDERS = {"EMPTY"}


@dataclass(frozen=True)
class NameDataset:
    """Balanced train/validation/test samples plus full split label counts."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_validation: np.ndarray
    y_validation: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    class_names: list[str]
    train_counts: dict[str, int]
    validation_counts: dict[str, int]
    test_counts: dict[str, int]
    selected_train_counts: dict[str, int]
    selected_validation_counts: dict[str, int]
    selected_test_counts: dict[str, int]
    train_filenames: list[str]
    validation_filenames: list[str]
    test_filenames: list[str]


def resolve_archive(archive_path: Path | None = None) -> Path:
    """Resolve the Kaggle ZIP path, allowing an environment override."""
    if archive_path is not None:
        return Path(archive_path).expanduser()
    configured = os.environ.get("KAGGLE_HANDWRITTEN_NAMES_ZIP")
    return Path(configured).expanduser() if configured else DEFAULT_ARCHIVE


def _normalize_label(value: str) -> str:
    return " ".join(value.strip().upper().split())


def _is_name(value: str) -> bool:
    return value not in _PLACEHOLDERS and bool(_NAME_PATTERN.fullmatch(value))


def _read_rows(archive: zipfile.ZipFile, csv_name: str) -> list[tuple[str, str]]:
    with archive.open(csv_name) as binary:
        reader = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))
        required = {"FILENAME", "IDENTITY"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected columns in {csv_name}; expected FILENAME and IDENTITY.")
        rows: list[tuple[str, str]] = []
        for row in reader:
            label = _normalize_label(row.get("IDENTITY", ""))
            filename = row.get("FILENAME", "").strip()
            if filename and _is_name(label):
                rows.append((filename, label))
    return rows


def _sample_rows(
    rows: list[tuple[str, str]],
    class_names: list[str],
    *,
    max_per_class: int,
    seed: int,
) -> list[tuple[str, str]]:
    by_class: dict[str, list[tuple[str, str]]] = defaultdict(list)
    allowed = set(class_names)
    for row in rows:
        if row[1] in allowed:
            by_class[row[1]].append(row)

    rng = np.random.default_rng(seed)
    selected: list[tuple[str, str]] = []
    for name in class_names:
        members = by_class[name]
        take = min(max_per_class, len(members))
        indices = rng.choice(len(members), size=take, replace=False)
        selected.extend(members[int(index)] for index in indices)
    return selected


def _sample_training_rows(
    rows: list[tuple[str, str]],
    class_names: list[str],
    *,
    max_per_class: int,
    seed: int,
) -> list[tuple[str, str]]:
    """Preserve the original 350/class sample and add deterministic new rows above it."""
    baseline_cap = min(max_per_class, 350)
    baseline = _sample_rows(rows, class_names, max_per_class=baseline_cap, seed=seed)
    if max_per_class <= baseline_cap:
        return baseline

    used_filenames = {filename for filename, _ in baseline}
    baseline_counts = Counter(label for _, label in baseline)
    by_class: dict[str, list[tuple[str, str]]] = defaultdict(list)
    allowed = set(class_names)
    for filename, label in rows:
        if label in allowed and filename not in used_filenames:
            by_class[label].append((filename, label))

    rng = np.random.default_rng(1986 + seed)
    selected = list(baseline)
    for name in class_names:
        available = by_class[name]
        total_for_class = baseline_counts[name] + len(available)
        target_count = min(max_per_class, total_for_class)
        needed = max(0, target_count - baseline_counts[name])
        order = rng.permutation(len(available))[:needed]
        selected.extend(available[int(index)] for index in order)
    return selected


def _load_images(
    archive: zipfile.ZipFile,
    rows: list[tuple[str, str]],
    *,
    image_directory: str,
    compact: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    images = np.empty((len(rows), IMAGE_SIZE[1], IMAGE_SIZE[0]), dtype=np.uint8 if compact else np.float32)
    labels: list[str] = []
    filenames: list[str] = []
    for index, (filename, label) in enumerate(rows):
        member = f"{image_directory}/{filename}"
        try:
            raw = archive.read(member)
        except KeyError as exc:
            raise FileNotFoundError(f"Image listed in the CSV is missing from the Kaggle ZIP: {member}") from exc
        with Image.open(io.BytesIO(raw)) as source:
            image = ImageOps.pad(
                source.convert("L"),
                IMAGE_SIZE,
                method=Image.Resampling.LANCZOS,
                color=255,
                centering=(0.5, 0.5),
            )
            images[index] = np.asarray(image, dtype=np.uint8) if compact else np.asarray(image, dtype=np.float32) / 255.0
        labels.append(label)
        filenames.append(filename)
    return images, np.asarray(labels, dtype=str), filenames


def load_name_dataset(
    archive_path: Path | None = None,
    *,
    num_classes: int = 12,
    train_per_class: int = 200,
    validation_per_class: int = 100,
    test_per_class: int = 200,
    load_validation: bool = True,
    load_test: bool = True,
    min_train_examples: int = 100,
    seed: int = 42,
    compact_images: bool = False,
) -> NameDataset:
    """Load a top-frequency fixed vocabulary without extracting the 1.35 GB ZIP.

    The vocabulary is chosen from training-label frequencies only. Validation and
    test label counts do not determine class selection.
    """
    path = resolve_archive(archive_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Kaggle archive not found at {path}. Download the CC0 dataset from "
            "https://www.kaggle.com/datasets/landlord/handwriting-recognition and place the ZIP there."
        )

    with zipfile.ZipFile(path) as archive:
        train_rows = _read_rows(archive, "written_name_train_v2.csv")
        validation_rows = (
            _read_rows(archive, "written_name_validation_v2.csv") if load_validation else []
        )
        test_rows = _read_rows(archive, "written_name_test_v2.csv") if load_test else []
        train_counts = Counter(label for _, label in train_rows)
        validation_counts = Counter(label for _, label in validation_rows)
        test_counts = Counter(label for _, label in test_rows)

        class_names = [
            label
            for label, count in sorted(train_counts.items(), key=lambda item: (-item[1], item[0]))
            if count >= min_train_examples
        ][:num_classes]
        if len(class_names) < 2:
            raise ValueError("Fewer than two labels meet the minimum training-sample threshold.")
        if load_validation:
            missing_validation = [name for name in class_names if validation_counts[name] == 0]
            if missing_validation:
                raise ValueError(f"Selected training labels are missing from validation: {missing_validation}")
        if load_test:
            missing_test = [name for name in class_names if test_counts[name] == 0]
            if missing_test:
                raise ValueError(f"Selected training labels are missing from test: {missing_test}")

        selected_train = _sample_training_rows(
            train_rows, class_names, max_per_class=train_per_class, seed=seed
        )
        selected_validation = (
            _sample_rows(
                validation_rows, class_names, max_per_class=validation_per_class, seed=seed + 1
            )
            if load_validation
            else []
        )
        selected_test = (
            _sample_rows(test_rows, class_names, max_per_class=test_per_class, seed=seed + 2)
            if load_test
            else []
        )
        x_train, y_train, train_filenames = _load_images(
            archive, selected_train, image_directory="train_v2/train", compact=compact_images
        )
        x_validation, y_validation, validation_filenames = _load_images(
            archive, selected_validation, image_directory="validation_v2/validation", compact=compact_images
        )
        if load_test:
            x_test, y_test, test_filenames = _load_images(
                archive, selected_test, image_directory="test_v2/test", compact=compact_images
            )
        else:
            x_test = np.empty((0, IMAGE_SIZE[1], IMAGE_SIZE[0]), dtype=np.float32)
            y_test = np.asarray([], dtype=str)
            test_filenames = []

    return NameDataset(
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        x_test=x_test,
        y_test=y_test,
        class_names=class_names,
        train_counts={name: int(train_counts[name]) for name in class_names},
        validation_counts={name: int(validation_counts[name]) for name in class_names},
        test_counts={name: int(test_counts[name]) for name in class_names},
        selected_train_counts=dict(Counter(y_train.tolist())),
        selected_validation_counts=dict(Counter(y_validation.tolist())),
        selected_test_counts=dict(Counter(y_test.tolist())),
        train_filenames=train_filenames,
        validation_filenames=validation_filenames,
        test_filenames=test_filenames,
    )
