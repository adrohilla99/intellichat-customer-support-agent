"""Training entry point for the IntelliChat intent classifier."""

import pathlib
import random

import numpy as np
import tensorflow as tf

from app.core.config import get_settings
from app.ml.models.intent_classifier import build_intent_classifier
from app.ml.training.dataset_builder import DatasetBuilder
from app.ml.utils.serialization import (
    build_training_metadata,
    save_label_map,
    save_metadata,
)

RANDOM_SEED = 42


def set_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def run_training(artifacts_dir: pathlib.Path | None = None) -> dict:
    """Train the intent classifier and persist artifacts.

    Args:
        artifacts_dir: Where to save the model and metadata. Defaults to
                       settings.model_artifacts_dir.

    Returns:
        Dict with val_accuracy and test_accuracy.
    """
    set_seeds()
    settings = get_settings()

    if artifacts_dir is None:
        artifacts_dir = pathlib.Path(settings.model_artifacts_dir)

    artifacts_dir.mkdir(parents=True, exist_ok=True)

    builder = DatasetBuilder()
    label_map = builder.build_label_map()
    texts, labels = builder.build_examples()
    splits = builder.split(texts, labels)

    num_classes = len(label_map)
    vocab_size = settings.vocab_size
    max_len = settings.max_sequence_length

    # Prepare numpy arrays
    x_train = np.array(splits["train"]["texts"])
    y_train = np.array(splits["train"]["labels"])
    x_val = np.array(splits["val"]["texts"])
    y_val = np.array(splits["val"]["labels"])
    x_test = np.array(splits["test"]["texts"])
    y_test = np.array(splits["test"]["labels"])

    # Reshape to (N, 1) - required by the string Input layer
    x_train = x_train.reshape(-1, 1)
    x_val = x_val.reshape(-1, 1)
    x_test = x_test.reshape(-1, 1)

    model = build_intent_classifier(
        vocab_size=vocab_size,
        num_classes=num_classes,
        max_len=max_len,
    )

    # Adapt the TextVectorization layer on training data
    vectorize_layer = model.get_layer("text_vectorization")
    vectorize_layer.adapt(tf.constant(x_train))

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(artifacts_dir / "checkpoint.keras"),
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]

    model.fit(
        tf.constant(x_train),
        y_train,
        validation_data=(tf.constant(x_val), y_val),
        epochs=40,
        batch_size=16,
        callbacks=callbacks,
        verbose=1,
    )

    _, val_acc = model.evaluate(tf.constant(x_val), y_val, verbose=0)
    _, test_acc = model.evaluate(tf.constant(x_test), y_test, verbose=0)

    model.save(str(artifacts_dir / "intent_classifier.keras"))

    metadata = build_training_metadata(
        num_classes=num_classes,
        vocab_size=vocab_size,
        max_len=max_len,
        val_accuracy=val_acc,
        test_accuracy=test_acc,
        label_map=label_map,
    )
    save_metadata(metadata, artifacts_dir)
    save_label_map(label_map, artifacts_dir)

    print(f"Training complete. Val accuracy: {val_acc:.4f}, Test accuracy: {test_acc:.4f}")
    print(f"Artifacts saved to: {artifacts_dir}")

    return {"val_accuracy": val_acc, "test_accuracy": test_acc}


if __name__ == "__main__":
    run_training()
