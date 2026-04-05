"""Evaluation script for a trained intent classifier artifact."""

import pathlib

import numpy as np

from app.core.config import get_settings
from app.ml.training.dataset_builder import DatasetBuilder
from app.ml.utils.metrics import class_accuracy
from app.ml.utils.serialization import load_label_map, load_metadata


def evaluate_artifact(artifacts_dir: pathlib.Path | None = None) -> None:
    """Load artifact and print evaluation metrics on the full dataset."""
    import tensorflow as tf

    settings = get_settings()
    if artifacts_dir is None:
        artifacts_dir = pathlib.Path(settings.model_artifacts_dir)

    metadata = load_metadata(artifacts_dir)
    label_map = load_label_map(artifacts_dir)

    model = tf.keras.models.load_model(str(artifacts_dir / "intent_classifier.keras"))

    builder = DatasetBuilder()
    texts, labels = builder.build_examples()
    x = np.array(texts).reshape(-1, 1)
    y = np.array(labels)

    predictions = model.predict(tf.constant(x), verbose=0)
    predicted_labels = predictions.argmax(axis=1).tolist()

    per_class = class_accuracy(labels, predicted_labels, label_map)

    print(f"Model trained at: {metadata.get('trained_at', 'unknown')}")
    print(f"Val accuracy (from training): {metadata.get('val_accuracy', 'N/A')}")
    print(f"Test accuracy (from training): {metadata.get('test_accuracy', 'N/A')}")
    print("\nPer-class accuracy:")
    for tag, acc in sorted(per_class.items(), key=lambda x: x[1]):
        print(f"  {tag:25s}: {acc:.2f}")


if __name__ == "__main__":
    evaluate_artifact()
