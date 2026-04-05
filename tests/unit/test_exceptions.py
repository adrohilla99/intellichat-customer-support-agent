"""Tests confirming exception hierarchy is importable and behaves correctly."""

import pytest

from app.core.exceptions import (
    ArtifactLoadError,
    DatasetValidationError,
    IntentClassifierNotLoadedError,
    SessionNotFoundError,
)


def test_intent_classifier_not_loaded_is_runtime_error() -> None:
    with pytest.raises(RuntimeError):
        raise IntentClassifierNotLoadedError("No artifact loaded")


def test_session_not_found_is_key_error() -> None:
    with pytest.raises(KeyError):
        raise SessionNotFoundError("unknown-session")


def test_dataset_validation_error_is_value_error() -> None:
    with pytest.raises(ValueError):
        raise DatasetValidationError("missing field")


def test_artifact_load_error_is_io_error() -> None:
    with pytest.raises(IOError):
        raise ArtifactLoadError("file missing")
