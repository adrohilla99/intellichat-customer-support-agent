"""TensorFlow intent classifier model factory.

Architecture: TextVectorization -> Embedding -> Bidirectional GRU -> Dense.

This is a character-aware text classification model that processes raw string
input directly. TextVectorization is included as the first layer so the saved
model artifact is fully self-contained and does not require external tokenization
at inference time.
"""

import tensorflow as tf


def build_intent_classifier(
    vocab_size: int,
    num_classes: int,
    max_len: int,
    embedding_dim: int = 64,
    gru_units: int = 64,
    dropout_rate: float = 0.3,
) -> tf.keras.Model:
    """Build and compile a GRU-based intent classifier.

    The model accepts raw string tensors. TextVectorization is the first layer
    so training and inference both receive the same preprocessing.

    Args:
        vocab_size: Size of the token vocabulary.
        num_classes: Number of intent classes.
        max_len: Maximum sequence length (sequences are padded/truncated).
        embedding_dim: Dimension of token embeddings.
        gru_units: Number of GRU units.
        dropout_rate: Dropout applied after GRU for regularization.

    Returns:
        Compiled Keras Model ready for training.
    """
    text_input = tf.keras.Input(shape=(1,), dtype=tf.string, name="text_input")

    vectorize_layer = tf.keras.layers.TextVectorization(
        max_tokens=vocab_size,
        output_mode="int",
        output_sequence_length=max_len,
        name="text_vectorization",
    )

    x = vectorize_layer(text_input)
    x = tf.keras.layers.Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        mask_zero=True,
        name="embedding",
    )(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.GRU(gru_units, dropout=dropout_rate),
        name="bi_gru",
    )(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="dense_hidden")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="dropout")(x)
    output = tf.keras.layers.Dense(num_classes, activation="softmax", name="intent_output")(x)

    model = tf.keras.Model(inputs=text_input, outputs=output, name="intent_classifier")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
