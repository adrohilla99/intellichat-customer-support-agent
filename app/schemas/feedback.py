"""Request and response schemas for feedback submission."""

from typing import Optional

from pydantic import BaseModel, Field


class FeedbackRequest(BaseModel):
    conversation_id: int = Field(..., gt=0)
    rating: int = Field(..., ge=1, le=5, description="Rating from 1 (poor) to 5 (excellent)")
    corrected_intent: Optional[str] = Field(None, max_length=64)
    corrected_response: Optional[str] = Field(None, max_length=2000)
    comment: Optional[str] = Field(None, max_length=500)


class FeedbackResponse(BaseModel):
    id: int
    conversation_id: int
    rating: int
    message: str = "Feedback recorded. Thank you."
