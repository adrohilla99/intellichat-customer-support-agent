"""Tests for the chat service turn handling with mocked predictor."""

from unittest.mock import MagicMock

import pytest

from app.ml.training.predict import PredictionResult
from app.services.chat_service import ChatService, ChatTurnResult
from app.services.context_service import ContextService
from app.services.response_service import ResponseOrchestrator


def make_prediction(intent: str, confidence: float, routing: str) -> PredictionResult:
    return PredictionResult(intent=intent, confidence=confidence, routing=routing, all_scores={})


@pytest.fixture
def chat_service() -> ChatService:
    predictor = MagicMock()
    predictor.predict.return_value = make_prediction("greeting", 0.92, "direct_answer")
    context_service = ContextService()
    orchestrator = ResponseOrchestrator()
    return ChatService(
        predictor=predictor, context_service=context_service, orchestrator=orchestrator
    )


def test_handle_turn_returns_chat_turn_result(chat_service: ChatService) -> None:
    result = chat_service.handle_turn("sess-001", "hello")
    assert isinstance(result, ChatTurnResult)


def test_handle_turn_increments_turn_number(chat_service: ChatService) -> None:
    result1 = chat_service.handle_turn("sess-multi", "hi")
    result2 = chat_service.handle_turn("sess-multi", "thanks")
    assert result1.turn_number == 1
    assert result2.turn_number == 2


def test_handle_turn_carries_session_context(chat_service: ChatService) -> None:
    chat_service.handle_turn("sess-ctx", "hello")
    context_service = chat_service._context_service
    ctx = context_service.get_or_create("sess-ctx")
    assert ctx.turn_count == 1
    assert ctx.previous_intent == "greeting"


def test_order_status_flow_asks_for_order_number() -> None:
    predictor = MagicMock()
    predictor.predict.return_value = make_prediction("order_status", 0.90, "direct_answer")
    context_service = ContextService()
    orchestrator = ResponseOrchestrator()
    service = ChatService(
        predictor=predictor, context_service=context_service, orchestrator=orchestrator
    )

    result = service.handle_turn("sess-order", "where is my order?")
    assert "order number" in result.bot_response.lower() or "order #" in result.bot_response.lower()


def test_second_turn_with_order_number_resolves_slot() -> None:
    predictor = MagicMock()
    predictor.predict.return_value = make_prediction("order_status", 0.90, "direct_answer")
    context_service = ContextService()
    orchestrator = ResponseOrchestrator()
    service = ChatService(
        predictor=predictor, context_service=context_service, orchestrator=orchestrator
    )

    # First turn: ask about order
    service.handle_turn("sess-slot", "where is my order?")
    # Second turn: provide order number
    result = service.handle_turn("sess-slot", "It is ORD-12345")
    # Should not ask for order number again
    assert "order number" not in result.bot_response.lower() or "ORD-12345" in result.bot_response
