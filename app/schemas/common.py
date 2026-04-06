"""Shared schema types used across multiple routes."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str = "0.1.0"
