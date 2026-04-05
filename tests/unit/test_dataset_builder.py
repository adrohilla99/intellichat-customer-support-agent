"""Tests for dataset builder: label encoding and train/val/test splits."""

import numpy as np
import pytest

from app.ml.training.dataset_builder import DatasetBuilder
from app.core.constants import SUPPORTED_INTENTS


@pytest.fixture
def builder() -> DatasetBuilder:
    return DatasetBuilder()


def test_builder_loads_dataset(builder: DatasetBuilder) -> None:
    data = builder.load_raw_data()
    assert "intents" in data
    assert len(data["intents"]) > 0


def test_label_map_covers_all_intents(builder: DatasetBuilder) -> None:
    label_map = builder.build_label_map()
    for intent in SUPPORTED_INTENTS:
        assert intent in label_map, f"Intent '{intent}' missing from label map"


def test_label_map_is_zero_indexed(builder: DatasetBuilder) -> None:
    label_map = builder.build_label_map()
    values = sorted(label_map.values())
    assert values[0] == 0
    assert values[-1] == len(label_map) - 1


def test_build_examples_returns_texts_and_labels(builder: DatasetBuilder) -> None:
    texts, labels = builder.build_examples()
    assert len(texts) == len(labels)
    assert len(texts) > 0
    assert all(isinstance(t, str) for t in texts)
    assert all(isinstance(l, int) for l in labels)


def test_split_produces_three_sets(builder: DatasetBuilder) -> None:
    texts, labels = builder.build_examples()
    splits = builder.split(texts, labels)
    assert "train" in splits
    assert "val" in splits
    assert "test" in splits


def test_split_sizes_add_up(builder: DatasetBuilder) -> None:
    texts, labels = builder.build_examples()
    splits = builder.split(texts, labels)
    total = (
        len(splits["train"]["texts"])
        + len(splits["val"]["texts"])
        + len(splits["test"]["texts"])
    )
    assert total == len(texts)


def test_no_label_leakage_across_splits(builder: DatasetBuilder) -> None:
    """Verify that text items don't appear in multiple splits."""
    texts, labels = builder.build_examples()
    splits = builder.split(texts, labels)
    train_set = set(splits["train"]["texts"])
    val_set = set(splits["val"]["texts"])
    test_set = set(splits["test"]["texts"])
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
