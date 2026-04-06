"""FastAPI application factory for IntelliChat.

Uses a factory pattern (create_app) so tests can inject mock predictors
without needing real trained artifacts on disk.
"""

import pathlib
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import get_db, init_db
from app.ml.training.predict import IntentPredictor
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.feedback import FeedbackRequest, FeedbackResponse
from app.schemas.session import SessionResponse, TurnSummary
from app.services.chat_service import ChatService
from app.services.context_service import ContextService
from app.services.feedback_service import FeedbackService
from app.services.response_service import ResponseOrchestrator

configure_logging()


def create_app(predictor_override: Optional[IntentPredictor] = None) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        predictor_override: If provided, use this predictor instead of loading
                            from disk. Useful for testing without ML artifacts.
    """
    settings = get_settings()

    context_service = ContextService()
    orchestrator = ResponseOrchestrator()

    predictor: IntentPredictor
    if predictor_override is not None:
        predictor = predictor_override
    else:
        predictor = IntentPredictor(
            artifacts_dir=pathlib.Path(settings.model_artifacts_dir)
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
        init_db()
        if predictor_override is None:
            try:
                predictor.load()
            except Exception as exc:
                import logging
                logging.getLogger(__name__).warning(
                    "Could not load model artifact: %s. Predictions will fail.", exc
                )
        yield

    app = FastAPI(
        title="IntelliChat API",
        description="Intent-classifying customer support chatbot API",
        version="0.1.0",
        lifespan=lifespan,
    )

    from app.api.routes.health import router as health_router
    from app.api.routes.metrics import router as metrics_router
    from app.db.repositories.conversation_repository import ConversationRepository

    app.include_router(health_router)
    app.include_router(metrics_router)

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest, session: Session = Depends(get_db)) -> ChatResponse:
        """Process a support message and return the bot's response."""
        chat_service = ChatService(
            predictor=predictor,
            context_service=context_service,
            orchestrator=orchestrator,
        )
        result = chat_service.handle_turn(
            session_id=request.session_id,
            user_message=request.message,
        )
        conv_repo = ConversationRepository(session)
        conv = conv_repo.save(
            session_id=result.session_id,
            user_message=result.user_message,
            bot_response=result.bot_response,
            intent=result.intent,
            confidence=result.confidence,
            routing=result.routing,
        )
        return ChatResponse(
            session_id=result.session_id,
            response=result.bot_response,
            intent=result.intent,
            confidence=result.confidence,
            routing=result.routing,
            turn_number=result.turn_number,
            conversation_id=conv.id,
        )

    @app.post("/feedback", response_model=FeedbackResponse)
    def submit_feedback(
        request: FeedbackRequest,
        session: Session = Depends(get_db),
    ) -> FeedbackResponse:
        """Submit quality rating and optional correction for a conversation turn."""
        service = FeedbackService(session)
        try:
            fb = service.submit_feedback(
                conversation_id=request.conversation_id,
                rating=request.rating,
                corrected_intent=request.corrected_intent,
                corrected_response=request.corrected_response,
                comment=request.comment,
            )
            return FeedbackResponse(
                id=fb.id,
                conversation_id=fb.conversation_id,
                rating=fb.rating,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/sessions/{session_id}", response_model=SessionResponse)
    def get_session(session_id: str) -> SessionResponse:
        """Return conversation history and context for a session."""
        if not context_service.session_exists(session_id):
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        ctx = context_service.get_or_create(session_id)
        history = [
            TurnSummary(
                user_message=user_msg,
                bot_response=bot_resp,
                intent=ctx.previous_intent or "unknown",
                confidence=0.0,
            )
            for user_msg, bot_resp in ctx.history
        ]
        return SessionResponse(
            session_id=session_id,
            turn_count=ctx.turn_count,
            previous_intent=ctx.previous_intent,
            history=history,
        )

    @app.post("/admin/retraining-preview")
    def retraining_preview(session: Session = Depends(get_db)) -> dict:
        """Return a preview of corrected examples available for retraining."""
        service = FeedbackService(session)
        examples = service.get_retraining_examples()
        return {
            "example_count": len(examples),
            "examples": examples[:10],
        }

    return app


# Module-level app instance for uvicorn
app = create_app()
