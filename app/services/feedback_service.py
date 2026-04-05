"""Service layer for feedback submission and statistics."""

from typing import Any, Optional

from sqlalchemy.orm import Session

from app.db.repositories.conversation_repository import ConversationRepository
from app.db.repositories.feedback_repository import FeedbackRepository
from app.db.models import Feedback


class FeedbackService:
    """Handles feedback submission and retraining data retrieval."""

    def __init__(self, session: Session) -> None:
        self._conv_repo = ConversationRepository(session)
        self._fb_repo = FeedbackRepository(session)

    def submit_feedback(
        self,
        conversation_id: int,
        rating: int,
        corrected_intent: Optional[str] = None,
        corrected_response: Optional[str] = None,
        comment: Optional[str] = None,
    ) -> Feedback:
        """Validate and persist user feedback.

        Raises:
            ValueError: if conversation_id does not exist or rating is out of range.
        """
        conv = self._conv_repo.get_by_id(conversation_id)
        if conv is None:
            raise ValueError(f"Conversation {conversation_id} not found")

        return self._fb_repo.save(
            conversation_id=conversation_id,
            rating=rating,
            corrected_intent=corrected_intent,
            corrected_response=corrected_response,
            comment=comment,
        )

    def get_stats(self) -> dict[str, Any]:
        """Return aggregate feedback statistics."""
        return self._fb_repo.get_stats()

    def get_retraining_examples(self) -> list[dict[str, Any]]:
        """Return examples suitable for augmenting the training dataset."""
        return self._fb_repo.get_retraining_examples()
