"""Tests for model artifact serialization utilities."""

import pathlib
import tempfile

import pytest

from app.ml.utils.serialization import (
    build_training_metadata,
    load_label_map,
    load_metadata,
    save_label_map,
    save_metadata,
)


@pytest.fixture
def tmp_artifacts(tmp_path: pathlib.Path) -> pathlib.Path:
    return tmp_path / "artifacts"


def test_save_and_load_metadata(tmp_artifacts: pathlib.Path) -> None:
    meta = {"val_accuracy": 0.92, "num_classes": 19}
    save_metadata(meta, tmp_artifacts)
    loaded = load_metadata(tmp_artifacts)
    assert loaded["val_accuracy"] == 0.92
    assert loaded["num_classes"] == 19


def test_load_metadata_raises_if_missing(tmp_artifacts: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_metadata(tmp_artifacts)


def test_save_and_load_label_map(tmp_artifacts: pathlib.Path) -> None:
    label_map = {"greeting": 0, "goodbye": 1, "fallback": 18}
    save_label_map(label_map, tmp_artifacts)
    loaded = load_label_map(tmp_artifacts)
    assert loaded["greeting"] == 0
    assert loaded["fallback"] == 18


def test_load_label_map_raises_if_missing(tmp_artifacts: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_label_map(tmp_artifacts)


def test_build_training_metadata_structure() -> None:
    label_map = {"greeting": 0, "fallback": 1}
    meta = build_training_metadata(
        num_classes=2,
        vocab_size=500,
        max_len=30,
        val_accuracy=0.88,
        test_accuracy=0.85,
        label_map=label_map,
    )
    assert meta["num_classes"] == 2
    assert meta["val_accuracy"] == 0.88
    assert "trained_at" in meta
    assert meta["architecture"] == "TextVectorization + Embedding + BiGRU + Dense"
