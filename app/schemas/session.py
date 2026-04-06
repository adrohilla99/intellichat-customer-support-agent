"""Response schemas for session inspection."""

from pydantic import BaseModel


class TurnSummary(BaseModel):
    user_message: str
    bot_response: str
    intent: str
    confidence: float


class SessionResponse(BaseModel):
    session_id: str
    turn_count: int
    previous_intent: str | None
    history: list[TurnSummary]
