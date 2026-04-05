"""Exports retraining-ready examples from corrected feedback records."""

import json
import pathlib
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from app.db.repositories.feedback_repository import FeedbackRepository


class RetrainingService:
    """Converts user feedback corrections into dataset augmentation exports.

    The export format matches the intents.json pattern structure so that
    corrections can be manually reviewed and merged into the training dataset.
    """

    def __init__(self, session: Session) -> None:
        self._fb_repo = FeedbackRepository(session)

    def export(self, output_path: pathlib.Path) -> dict[str, Any]:
        """Export correction examples to a JSON file.

        Args:
            output_path: File path for the exported JSON.

        Returns:
            Summary dict with example count and output path.
        """
        examples = self._fb_repo.get_retraining_examples()

        export_data = {
            "exported_at": datetime.utcnow().isoformat(),
            "example_count": len(examples),
            "corrections": examples,
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as f:
            json.dump(export_data, f, indent=2)

        return {
            "example_count": len(examples),
            "output_path": str(output_path),
        }
