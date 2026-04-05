"""Repository for conversation turn persistence."""

from typing import Optional

from sqlalchemy.orm import Session

from app.db.models import Conversation


class ConversationRepository:
    """Data access layer for conversation records."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def save(
        self,
        session_id: str,
        user_message: str,
        bot_response: str,
        intent: str,
        confidence: float,
        routing: str,
    ) -> Conversation:
        """Persist a conversation turn and return the saved record."""
        conv = Conversation(
            session_id=session_id,
            user_message=user_message,
            bot_response=bot_response,
            intent=intent,
            confidence=confidence,
            routing=routing,
        )
        self._session.add(conv)
        self._session.flush()  # Get the ID without committing
        return conv

    def get_by_session(self, session_id: str) -> list[Conversation]:
        """Return all conversation turns for a given session, ordered by time."""
        return (
            self._session.query(Conversation)
            .filter(Conversation.session_id == session_id)
            .order_by(Conversation.created_at)
            .all()
        )

    def get_by_id(self, conversation_id: int) -> Optional[Conversation]:
        """Return a conversation by primary key."""
        return self._session.get(Conversation, conversation_id)
