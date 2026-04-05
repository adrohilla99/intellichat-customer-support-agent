"""CLI wrapper for running model training."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from app.ml.training.train import run_training

if __name__ == "__main__":
    run_training()
