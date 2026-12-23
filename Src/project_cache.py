"""Persist locally trained dashboard runs so a restart can reuse them."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from src.dataset import PROJECT_ROOT, resolve_archive
from src.pipeline import ProjectRun, prepare_project


def load_or_prepare_project(
    *, num_classes: int = 25, train_per_class: int = 900,
    validation_per_class: int = 200, scaler_name: str = "StandardScaler",
    include_pixels: bool = False,
) -> ProjectRun:
    """Reuse only caches matching the archive, source code, and configuration."""
    archive = resolve_archive().resolve()
    stat = archive.stat()
    config = {
        "num_classes": num_classes, "train_per_class": train_per_class,
        "validation_per_class": validation_per_class, "scaler_name": scaler_name,
        "include_pixels": include_pixels, "archive": str(archive),
        "archive_size": stat.st_size, "archive_mtime_ns": stat.st_mtime_ns,
        "numpy": np.__version__, "sklearn": sklearn.__version__,
    }
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for source in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    cache_dir = PROJECT_ROOT / "models" / "dashboard_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"names_{num_classes}_{digest.hexdigest()[:16]}.joblib"
    if cache_path.is_file():
        return joblib.load(cache_path)

    with threadpool_limits(limits=4):
        run = prepare_project(
            num_classes=num_classes, train_per_class=train_per_class,
            validation_per_class=validation_per_class, scaler_name=scaler_name,
            include_pixels=include_pixels,
        )
    with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".tmp", delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        joblib.dump(run, temp_path, compress=1)
        temp_path.replace(cache_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return run
