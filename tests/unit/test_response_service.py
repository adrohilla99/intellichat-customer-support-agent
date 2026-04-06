"""Tests for the response orchestration layer."""


class TestResponseOrchestrator:
    def setup_method(self) -> None:
        from app.services.context_service import SessionContext
        from app.services.response_service import ResponseOrchestrator

        self.orchestrator = ResponseOrchestrator()
        self.ctx = SessionContext(session_id="test-sess")

    def test_greeting_returns_direct_response(self) -> None:
        from app.ml.training.predict import PredictionResult

        result = PredictionResult(
            intent="greeting", confidence=0.92, routing="direct_answer", all_scores={}
        )
        response = self.orchestrator.respond(result, self.ctx, "hello")
        assert isinstance(response, str)
        assert len(response) > 0

    def test_order_status_without_slot_asks_for_order_number(self) -> None:
        from app.ml.training.predict import PredictionResult

        result = PredictionResult(
            intent="order_status", confidence=0.88, routing="direct_answer", all_scores={}
        )
        response = self.orchestrator.respond(result, self.ctx, "where is my order?")
        assert "order number" in response.lower() or "order #" in response.lower()

    def test_order_status_with_slot_gives_direct_response(self) -> None:
        from app.ml.training.predict import PredictionResult

        self.ctx.set_slot("order_number", "ORD-555")
        result = PredictionResult(
            intent="order_status", confidence=0.88, routing="direct_answer", all_scores={}
        )
        response = self.orchestrator.respond(result, self.ctx, "where is my order?")
        # Should not ask for order number again
        assert "ORD-555" in response or "status" in response.lower() or "track" in response.lower()

    def test_fallback_routing_returns_safe_response(self) -> None:
        from app.ml.training.predict import PredictionResult

        result = PredictionResult(
            intent="fallback", confidence=0.20, routing="fallback", all_scores={}
        )
        response = self.orchestrator.respond(result, self.ctx, "asdfgh random")
        assert isinstance(response, str)
        # Should not be empty and should suggest help options
        assert len(response) > 20

    def test_escalation_intent_suggests_handoff(self) -> None:
        from app.ml.training.predict import PredictionResult

        result = PredictionResult(
            intent="escalation_request", confidence=0.90, routing="direct_answer", all_scores={}
        )
        response = self.orchestrator.respond(result, self.ctx, "I want to talk to a human")
        response_lower = response.lower()
        assert any(
            word in response_lower for word in ["agent", "human", "escalat", "transfer", "support"]
        )

    def test_complaint_intent_is_empathetic(self) -> None:
        from app.ml.training.predict import PredictionResult

        result = PredictionResult(
            intent="complaint", confidence=0.85, routing="direct_answer", all_scores={}
        )
        response = self.orchestrator.respond(result, self.ctx, "this is terrible")
        response_lower = response.lower()
        assert any(
            word in response_lower for word in ["sorry", "apologize", "understand", "frustrat"]
        )
