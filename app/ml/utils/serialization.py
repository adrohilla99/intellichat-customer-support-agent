"""Utilities for saving and loading model artifacts."""

import json
import pathlib
from datetime import datetime
from typing import Any


def save_metadata(metadata: dict[str, Any], artifacts_dir: pathlib.Path) -> None:
    """Persist model metadata to artifacts_dir/metadata.json."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    path = artifacts_dir / "metadata.json"
    with path.open("w") as f:
        json.dump(metadata, f, indent=2)


def load_metadata(artifacts_dir: pathlib.Path) -> dict[str, Any]:
    """Load metadata.json from artifacts_dir.

    Raises:
        FileNotFoundError: if metadata.json is missing.
    """
    path = artifacts_dir / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"metadata.json not found in {artifacts_dir}")
    with path.open() as f:
        result: dict[str, Any] = json.load(f)
        return result


def save_label_map(label_map: dict[str, int], artifacts_dir: pathlib.Path) -> None:
    """Persist label_map to artifacts_dir/label_map.json."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    path = artifacts_dir / "label_map.json"
    with path.open("w") as f:
        json.dump(label_map, f, indent=2)


def load_label_map(artifacts_dir: pathlib.Path) -> dict[str, int]:
    """Load label_map.json from artifacts_dir."""
    path = artifacts_dir / "label_map.json"
    if not path.exists():
        raise FileNotFoundError(f"label_map.json not found in {artifacts_dir}")
    with path.open() as f:
        result: dict[str, int] = json.load(f)
        return result


def build_training_metadata(
    num_classes: int,
    vocab_size: int,
    max_len: int,
    val_accuracy: float,
    test_accuracy: float,
    label_map: dict[str, int],
) -> dict[str, Any]:
    """Construct a metadata dict to be saved alongside the model artifact."""
    return {
        "trained_at": datetime.utcnow().isoformat(),
        "num_classes": num_classes,
        "vocab_size": vocab_size,
        "max_sequence_length": max_len,
        "val_accuracy": round(val_accuracy, 4),
        "test_accuracy": round(test_accuracy, 4),
        "label_map": label_map,
        "architecture": "TextVectorization + Embedding + BiGRU + Dense",
    }
