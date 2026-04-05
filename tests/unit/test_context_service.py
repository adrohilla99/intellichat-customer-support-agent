"""Tests for the session context manager."""

import pytest
from app.services.context_service import SessionContext, ContextService


class TestSessionContext:
    def test_new_session_has_no_history(self) -> None:
        ctx = SessionContext(session_id="sess-001")
        assert ctx.turn_count == 0
        assert ctx.previous_intent is None
        assert ctx.slots == {}

    def test_session_id_stored(self) -> None:
        ctx = SessionContext(session_id="test-abc")
        assert ctx.session_id == "test-abc"

    def test_add_turn_increments_count(self) -> None:
        ctx = SessionContext(session_id="sess-001")
        ctx.add_turn(intent="greeting", user_message="hello", bot_response="hi")
        assert ctx.turn_count == 1

    def test_add_turn_updates_previous_intent(self) -> None:
        ctx = SessionContext(session_id="sess-001")
        ctx.add_turn(intent="order_status", user_message="where is my order?", bot_response="...")
        assert ctx.previous_intent == "order_status"

    def test_set_slot_stores_value(self) -> None:
        ctx = SessionContext(session_id="sess-001")
        ctx.set_slot("order_number", "ORD-12345")
        assert ctx.get_slot("order_number") == "ORD-12345"

    def test_get_missing_slot_returns_none(self) -> None:
        ctx = SessionContext(session_id="sess-001")
        assert ctx.get_slot("order_number") is None

    def test_reset_clears_context(self) -> None:
        ctx = SessionContext(session_id="sess-001")
        ctx.add_turn(intent="greeting", user_message="hi", bot_response="hello")
        ctx.set_slot("order_number", "ORD-999")
        ctx.reset()
        assert ctx.turn_count == 0
        assert ctx.previous_intent is None
        assert ctx.slots == {}


class TestContextService:
    def setup_method(self) -> None:
        self.service = ContextService()

    def test_get_or_create_returns_new_session(self) -> None:
        ctx = self.service.get_or_create("new-session-123")
        assert ctx.session_id == "new-session-123"
        assert ctx.turn_count == 0

    def test_get_or_create_returns_same_instance(self) -> None:
        ctx1 = self.service.get_or_create("sess-abc")
        ctx1.set_slot("order_number", "ORD-111")
        ctx2 = self.service.get_or_create("sess-abc")
        assert ctx2.get_slot("order_number") == "ORD-111"

    def test_session_exists_returns_true_for_known_session(self) -> None:
        self.service.get_or_create("known-session")
        assert self.service.session_exists("known-session")

    def test_session_exists_returns_false_for_unknown(self) -> None:
        assert not self.service.session_exists("no-such-session-xyz")

    def test_delete_session_removes_it(self) -> None:
        self.service.get_or_create("to-delete")
        self.service.delete_session("to-delete")
        assert not self.service.session_exists("to-delete")
