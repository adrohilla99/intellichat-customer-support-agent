"""CLI wrapper for evaluating a trained model artifact."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from app.ml.training.evaluate import evaluate_artifact

if __name__ == "__main__":
    evaluate_artifact()
