"""Validates the intents dataset against required schema and integrity rules."""

import json
import pathlib
from typing import Any

from app.core.exceptions import DatasetValidationError


REQUIRED_FIELDS = {"tag", "patterns", "responses"}
MIN_PATTERNS = 3
MIN_RESPONSES = 2


def load_and_validate(dataset_path: pathlib.Path) -> dict[str, Any]:
    """Load the intents JSON and validate its structure.

    Raises:
        DatasetValidationError: if file is missing, malformed, or fails checks.
    """
    if not dataset_path.exists():
        raise DatasetValidationError(f"Dataset not found: {dataset_path}")

    try:
        with dataset_path.open() as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(f"Invalid JSON: {exc}") from exc

    if "intents" not in data:
        raise DatasetValidationError("Dataset missing top-level 'intents' key")

    tags_seen: set[str] = set()
    for intent in data["intents"]:
        missing = REQUIRED_FIELDS - intent.keys()
        if missing:
            raise DatasetValidationError(
                f"Intent missing fields {missing}: {intent.get('tag', '?')}"
            )
        tag = intent["tag"]
        if tag in tags_seen:
            raise DatasetValidationError(f"Duplicate intent tag: {tag}")
        tags_seen.add(tag)

        if len(intent["patterns"]) < MIN_PATTERNS:
            raise DatasetValidationError(
                f"Intent '{tag}' has {len(intent['patterns'])} patterns, need {MIN_PATTERNS}"
            )
        if len(intent["responses"]) < MIN_RESPONSES:
            raise DatasetValidationError(
                f"Intent '{tag}' has {len(intent['responses'])} responses, need {MIN_RESPONSES}"
            )
        for p in intent["patterns"]:
            if not isinstance(p, str) or not p.strip():
                raise DatasetValidationError(
                    f"Empty or non-string pattern in intent '{tag}'"
                )

    return data
