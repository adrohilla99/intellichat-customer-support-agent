"""Request and response schemas for the chat endpoint."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(
        ..., min_length=1, max_length=64, description="Unique session identifier"
    )
    message: str = Field(..., min_length=1, max_length=2000, description="User's support message")


class ChatResponse(BaseModel):
    session_id: str
    response: str
    intent: str
    confidence: float
    routing: str
    turn_number: int
    conversation_id: int
