"""Optional pretrained English handwriting OCR for one cropped word or line."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps


MODEL_ID = "microsoft/trocr-base-handwritten"


def load_handwriting_reader():
    """Load TrOCR lazily so the course classifiers do not require torch."""
    import os

    project_root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(project_root / "models" / "huggingface"))

    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    processor = TrOCRProcessor.from_pretrained(MODEL_ID)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID)
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    model.eval()
    return processor, model, torch


def recognize_uploaded_word(image_bytes: bytes, reader) -> tuple[Image.Image, str]:
    """Autocontrast and transcribe one already-cropped handwritten word image."""
    processor, model, torch = reader
    with Image.open(BytesIO(image_bytes)) as source:
        cleaned = ImageOps.autocontrast(ImageOps.exif_transpose(source).convert("L"))

    pixel_values = processor(images=cleaned.convert("RGB"), return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(next(model.parameters()).device)
    with torch.inference_mode():
        generated = model.generate(pixel_values, max_new_tokens=48)
    text = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    return cleaned, text


def normalize_name_text(value: str) -> str:
    """Normalize OCR and dataset labels for case and punctuation-insensitive matching."""
    return "".join(character for character in value.upper() if character.isalnum())


def _edit_distance(left: str, right: str) -> int:
    """Return Levenshtein distance for two short normalized name strings."""
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row, left_character in enumerate(left, start=1):
        current = [row]
        for column, right_character in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_character != right_character),
                )
            )
        previous = current
    return previous[-1]


def match_name_to_labels(text: str, labels: list[str]) -> tuple[str | None, str]:
    """Match OCR text to a known label, marking one-character corrections for review."""
    normalized = normalize_name_text(text)
    if not normalized:
        return None, "No text detected"

    normalized_labels = {normalize_name_text(label): label for label in labels}
    if normalized in normalized_labels:
        return normalized_labels[normalized], "Exact match"

    distances = {
        label: _edit_distance(normalized, candidate)
        for candidate, label in normalized_labels.items()
    }
    minimum = min(distances.values())
    nearest = [label for label, distance in distances.items() if distance == minimum]
    if minimum == 1 and len(nearest) == 1:
        return nearest[0], "Possible one-character match; review"
    return None, "No close dataset match; review"
