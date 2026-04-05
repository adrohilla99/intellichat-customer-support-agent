"""Smoke tests for the TensorFlow intent classifier model factory."""

import numpy as np
import pytest
import tensorflow as tf

from app.ml.models.intent_classifier import build_intent_classifier


def test_model_builds_without_error() -> None:
    model = build_intent_classifier(vocab_size=100, num_classes=19, max_len=50)
    assert model is not None


def test_model_is_keras_model() -> None:
    model = build_intent_classifier(vocab_size=100, num_classes=19, max_len=50)
    assert isinstance(model, tf.keras.Model)


def test_model_output_shape() -> None:
    model = build_intent_classifier(vocab_size=100, num_classes=19, max_len=50)
    # Adapt the TextVectorization layer before prediction (required in Keras 3)
    vl = model.get_layer("text_vectorization")
    vl.adapt(tf.constant([["hello world order status"]]))
    dummy_input = tf.constant([["hello world order status"]])
    output = model.predict(dummy_input, verbose=0)
    assert output.shape == (1, 19)


def test_model_output_sums_to_one() -> None:
    model = build_intent_classifier(vocab_size=100, num_classes=19, max_len=50)
    # Adapt the TextVectorization layer before prediction (required in Keras 3)
    vl = model.get_layer("text_vectorization")
    vl.adapt(tf.constant([["refund please"]]))
    dummy_input = tf.constant([["refund please"]])
    output = model.predict(dummy_input, verbose=0)
    assert abs(output.sum() - 1.0) < 1e-5
