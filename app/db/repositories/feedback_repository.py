"""Repository for feedback persistence and retraining data export."""

from typing import Any, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.models import Conversation, Feedback


class FeedbackRepository:
    """Data access layer for feedback records and retraining export."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def save(
        self,
        conversation_id: int,
        rating: int,
        corrected_intent: Optional[str],
        corrected_response: Optional[str],
        comment: Optional[str],
    ) -> Feedback:
        """Persist user feedback and return the saved record."""
        if not 1 <= rating <= 5:
            raise ValueError(f"Rating must be between 1 and 5, got {rating}")

        fb = Feedback(
            conversation_id=conversation_id,
            rating=rating,
            corrected_intent=corrected_intent,
            corrected_response=corrected_response,
            comment=comment,
        )
        self._session.add(fb)
        self._session.flush()
        return fb

    def get_retraining_examples(self) -> list[dict[str, Any]]:
        """Return feedback records that have a corrected_intent set.

        These are cases where the model predicted wrong and the user corrected it.
        Each returned dict contains the original user message and the correct label,
        suitable for inclusion in a new training dataset.
        """
        results = (
            self._session.query(Feedback, Conversation)
            .join(Conversation, Feedback.conversation_id == Conversation.id)
            .filter(Feedback.corrected_intent.isnot(None))
            .all()
        )
        return [
            {
                "user_message": conv.user_message,
                "original_intent": conv.intent,
                "corrected_intent": fb.corrected_intent,
                "corrected_response": fb.corrected_response,
                "rating": fb.rating,
            }
            for fb, conv in results
        ]

    def get_stats(self) -> dict[str, Any]:
        """Return aggregate feedback statistics."""
        total = self._session.query(func.count(Feedback.id)).scalar() or 0
        avg_rating = self._session.query(func.avg(Feedback.rating)).scalar()
        corrections = (
            self._session.query(func.count(Feedback.id))
            .filter(Feedback.corrected_intent.isnot(None))
            .scalar() or 0
        )
        return {
            "total_feedback": total,
            "average_rating": round(float(avg_rating), 2) if avg_rating else 0.0,
            "correction_count": corrections,
        }
