"""Builds training, validation, and test splits from the intents dataset."""

import json
import pathlib
import random
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from app.core.constants import SUPPORTED_INTENTS
from app.ml.preprocessing.normalizer import TextNormalizer

DATASET_PATH = pathlib.Path("app/ml/datasets/intents.json")
RANDOM_SEED = 42


class DatasetBuilder:
    """Converts the intents JSON into numpy-ready train/val/test splits.

    The label map is derived from SUPPORTED_INTENTS to guarantee stable
    ordering across runs, not from the dataset order.
    """

    def __init__(self, dataset_path: pathlib.Path = DATASET_PATH) -> None:
        self._path = dataset_path
        self._normalizer = TextNormalizer()

    def load_raw_data(self) -> dict[str, Any]:
        """Load the raw intents JSON file."""
        with self._path.open() as f:
            result: dict[str, Any] = json.load(f)
            return result

    def build_label_map(self) -> dict[str, int]:
        """Return a stable tag -> integer mapping based on SUPPORTED_INTENTS order."""
        return {tag: idx for idx, tag in enumerate(SUPPORTED_INTENTS)}

    def build_examples(self) -> tuple[list[str], list[int]]:
        """Return (texts, label_indices) pairs from all intent patterns.

        Each pattern is preprocessed and joined back to a string for use
        with TensorFlow's TextVectorization layer.
        """
        data = self.load_raw_data()
        label_map = self.build_label_map()

        texts: list[str] = []
        labels: list[int] = []

        for intent in data["intents"]:
            tag = intent["tag"]
            if tag not in label_map:
                continue
            label_idx = label_map[tag]
            for pattern in intent["patterns"]:
                tokens = self._normalizer.process(pattern)
                if tokens:
                    texts.append(" ".join(tokens))
                    labels.append(label_idx)

        return texts, labels

    def split(
        self,
        texts: list[str],
        labels: list[int],
        val_size: float = 0.15,
        test_size: float = 0.15,
    ) -> dict[str, dict[str, list]]:
        """Split examples into train, val, and test sets.

        Stratified split is used so each intent class appears in all three splits.
        With small datasets this may be approximate.
        """
        random.seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)

        x_train_val, x_test, y_train_val, y_test = train_test_split(
            texts,
            labels,
            test_size=test_size,
            random_state=RANDOM_SEED,
            stratify=labels,
        )
        adjusted_val = val_size / (1.0 - test_size)
        x_train, x_val, y_train, y_val = train_test_split(
            x_train_val,
            y_train_val,
            test_size=adjusted_val,
            random_state=RANDOM_SEED,
            stratify=y_train_val,
        )

        return {
            "train": {"texts": x_train, "labels": y_train},
            "val": {"texts": x_val, "labels": y_val},
            "test": {"texts": x_test, "labels": y_test},
        }
