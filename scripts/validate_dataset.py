"""CLI script to validate the intent dataset."""

import pathlib
import sys

from app.ml.datasets.validator import load_and_validate
from app.core.exceptions import DatasetValidationError


def main() -> None:
    path = pathlib.Path("app/ml/datasets/intents.json")
    try:
        data = load_and_validate(path)
        intent_count = len(data["intents"])
        print(f"Dataset valid: {intent_count} intents loaded from {path}")
    except DatasetValidationError as exc:
        print(f"Dataset validation failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
