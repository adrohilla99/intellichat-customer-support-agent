"""Integration tests for conversation and feedback repositories."""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.db.base import Base
from app.db.repositories.conversation_repository import ConversationRepository
from app.db.repositories.feedback_repository import FeedbackRepository


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session


class TestConversationRepository:
    def test_save_and_retrieve_conversation(self, db_session: Session) -> None:
        repo = ConversationRepository(db_session)
        conv = repo.save(
            session_id="sess-001",
            user_message="hello",
            bot_response="hi there",
            intent="greeting",
            confidence=0.92,
            routing="direct_answer",
        )
        assert conv.id is not None
        assert conv.session_id == "sess-001"
        assert conv.intent == "greeting"

    def test_get_by_session_id(self, db_session: Session) -> None:
        repo = ConversationRepository(db_session)
        repo.save("sess-002", "hi", "hello!", "greeting", 0.90, "direct_answer")
        repo.save(
            "sess-002",
            "where is my order?",
            "what's your order?",
            "order_status",
            0.88,
            "direct_answer",
        )
        convs = repo.get_by_session(session_id="sess-002")
        assert len(convs) == 2

    def test_get_by_unknown_session_returns_empty(self, db_session: Session) -> None:
        repo = ConversationRepository(db_session)
        result = repo.get_by_session("unknown-sess")
        assert result == []


class TestFeedbackRepository:
    def test_save_and_retrieve_feedback(self, db_session: Session) -> None:
        conv_repo = ConversationRepository(db_session)
        conv = conv_repo.save("sess-fb", "hello", "hi!", "greeting", 0.95, "direct_answer")

        fb_repo = FeedbackRepository(db_session)
        fb = fb_repo.save(
            conversation_id=conv.id,
            rating=5,
            corrected_intent=None,
            corrected_response=None,
            comment="Perfect response",
        )
        assert fb.id is not None
        assert fb.rating == 5
        assert fb.conversation_id == conv.id

    def test_save_feedback_with_correction(self, db_session: Session) -> None:
        conv_repo = ConversationRepository(db_session)
        conv = conv_repo.save(
            "sess-fb2", "order?", "what's your email?", "account_access", 0.65, "direct_answer"
        )

        fb_repo = FeedbackRepository(db_session)
        fb = fb_repo.save(
            conversation_id=conv.id,
            rating=2,
            corrected_intent="order_status",
            corrected_response="I can check your order. What's the order number?",
            comment="Wrong intent detected",
        )
        assert fb.corrected_intent == "order_status"

    def test_get_retraining_examples(self, db_session: Session) -> None:
        conv_repo = ConversationRepository(db_session)
        fb_repo = FeedbackRepository(db_session)

        conv = conv_repo.save(
            "sess-rt", "track my package", "...", "account_access", 0.55, "direct_answer"
        )
        fb_repo.save(
            conversation_id=conv.id,
            rating=1,
            corrected_intent="order_status",
            corrected_response=None,
            comment=None,
        )

        examples = fb_repo.get_retraining_examples()
        assert len(examples) >= 1
        assert examples[0]["corrected_intent"] == "order_status"

    def test_feedback_stats(self, db_session: Session) -> None:
        conv_repo = ConversationRepository(db_session)
        fb_repo = FeedbackRepository(db_session)

        for i, rating in enumerate([5, 4, 2, 1]):
            conv = conv_repo.save(f"sess-stat-{i}", "hi", "hello", "greeting", 0.9, "direct_answer")
            fb_repo.save(
                conversation_id=conv.id,
                rating=rating,
                corrected_intent=None,
                corrected_response=None,
                comment=None,
            )

        stats = fb_repo.get_stats()
        assert stats["total_feedback"] == 4
        assert stats["average_rating"] == pytest.approx(3.0)
