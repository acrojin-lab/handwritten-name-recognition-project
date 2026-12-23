"""Audit Kaggle's handwritten-name labels without extracting its image archive."""

from __future__ import annotations

import csv
import io
import re
import zipfile
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = PROJECT_ROOT / "data" / "raw" / "english_names" / "kaggle_handwriting_recognition.zip"


def read_labels(archive: zipfile.ZipFile, filename: str) -> list[str]:
    with archive.open(filename) as data:
        rows = csv.DictReader(io.TextIOWrapper(data, encoding="utf-8-sig", newline=""))
        return [row["IDENTITY"].strip().upper() for row in rows if row.get("IDENTITY", "").strip()]


def is_name_label(label: str) -> bool:
    return label != "EMPTY" and bool(re.fullmatch(r"[A-Z]+(?:[ '-][A-Z]+)*", label))


def main() -> None:
    with zipfile.ZipFile(ARCHIVE) as archive:
        train = read_labels(archive, "written_name_train_v2.csv")
        validation = read_labels(archive, "written_name_validation_v2.csv")
        test = read_labels(archive, "written_name_test_v2.csv")

    train_counts = Counter(label for label in train if is_name_label(label))
    validation_counts = Counter(label for label in validation if is_name_label(label))
    test_counts = Counter(label for label in test if is_name_label(label))
    overlapping = set(train_counts) & set(validation_counts)

    print(f"Labeled rows: train={len(train)}, validation={len(validation)}, test={len(test)}")
    print(f"Alphabetic name rows: train={sum(train_counts.values())}, validation={sum(validation_counts.values())}, test={sum(test_counts.values())}")
    print(f"Unique training labels: {len(train_counts)}")
    for minimum in (2, 5, 10, 20, 50, 100):
        eligible = [name for name, count in train_counts.items() if count >= minimum and validation_counts[name] > 0]
        print(f"Classes with >= {minimum} train examples and >=1 validation example: {len(eligible)}")
    print(f"Training labels also present in validation: {len(overlapping)}")
    print("Most frequent shared labels (excluding placeholders):")
    for name, count in sorted(train_counts.items(), key=lambda item: (-item[1], item[0])):
        if name in overlapping:
            print(f"  {name}: train={count}, validation={validation_counts[name]}, test={test_counts[name]}")
        if name in overlapping and sum(
            1 for candidate in train_counts if candidate in overlapping and train_counts[candidate] >= count
        ) >= 20:
            break


if __name__ == "__main__":
    main()
