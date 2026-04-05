"""Orchestrates a full chat turn: preprocess -> predict -> context -> respond."""

from dataclasses import dataclass

from app.ml.training.predict import IntentPredictor, PredictionResult
from app.services.context_service import ContextService, SessionContext
from app.services.response_service import ResponseOrchestrator


@dataclass
class ChatTurnResult:
    """Output of a single chat turn.

    Attributes:
        session_id: The session this turn belongs to.
        user_message: The raw input from the user.
        bot_response: The selected response string.
        intent: Classified intent tag.
        confidence: Classifier confidence (0.0-1.0).
        routing: Confidence routing decision.
        turn_number: Sequential turn number within the session.
    """

    session_id: str
    user_message: str
    bot_response: str
    intent: str
    confidence: float
    routing: str
    turn_number: int


class ChatService:
    """Handles a single conversation turn end-to-end.

    Dependencies are injected to allow testing without real ML artifacts.

    Args:
        predictor: Loaded IntentPredictor instance.
        context_service: Session context manager.
        orchestrator: Response selection logic.
    """

    def __init__(
        self,
        predictor: IntentPredictor,
        context_service: ContextService,
        orchestrator: ResponseOrchestrator,
    ) -> None:
        self._predictor = predictor
        self._context_service = context_service
        self._orchestrator = orchestrator

    def handle_turn(self, session_id: str, user_message: str) -> ChatTurnResult:
        """Process one user message and return the bot's response.

        Args:
            session_id: Unique session identifier.
            user_message: Raw text from the user.

        Returns:
            ChatTurnResult with response and diagnostic metadata.
        """
        context: SessionContext = self._context_service.get_or_create(session_id)
        prediction: PredictionResult = self._predictor.predict(user_message)
        response = self._orchestrator.respond(prediction, context, user_message)
        context.add_turn(
            intent=prediction.intent,
            user_message=user_message,
            bot_response=response,
        )

        return ChatTurnResult(
            session_id=session_id,
            user_message=user_message,
            bot_response=response,
            intent=prediction.intent,
            confidence=prediction.confidence,
            routing=prediction.routing,
            turn_number=context.turn_count,
        )
