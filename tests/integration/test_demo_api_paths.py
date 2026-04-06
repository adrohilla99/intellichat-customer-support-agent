"""Integration tests for the API paths used by the Streamlit demo.

The demo uses POST /chat, POST /feedback, GET /health, GET /sessions/{id}.
These tests verify those paths work correctly for the demo's usage patterns.
"""

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.session import get_db
from app.main import create_app
from app.ml.training.predict import PredictionResult


@pytest.fixture
def demo_client():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)

    mock_predictor = MagicMock()
    mock_predictor.predict.return_value = PredictionResult(
        intent="order_status",
        confidence=0.88,
        routing="direct_answer",
        all_scores={"order_status": 0.88},
    )

    app = create_app(predictor_override=mock_predictor)

    def override_get_db():
        with Session(engine) as session:
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise

    app.dependency_overrides[get_db] = override_get_db
    return TestClient(app)


def test_demo_health_check(demo_client: TestClient) -> None:
    response = demo_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_demo_chat_flow(demo_client: TestClient) -> None:
    """Simulate a demo chat message and verify structured response."""
    resp = demo_client.post(
        "/chat",
        json={"session_id": "demo-user-001", "message": "Where is my order?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "response" in data
    assert "conversation_id" in data
    assert data["intent"] == "order_status"
    assert isinstance(data["confidence"], float)
    assert data["routing"] in ("direct_answer", "clarifying_question", "fallback")


def test_demo_feedback_after_chat(demo_client: TestClient) -> None:
    chat_resp = demo_client.post(
        "/chat",
        json={"session_id": "demo-fb-001", "message": "I want a refund"},
    )
    conv_id = chat_resp.json()["conversation_id"]

    fb_resp = demo_client.post(
        "/feedback",
        json={"conversation_id": conv_id, "rating": 4, "comment": "Good but could be faster"},
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json()["rating"] == 4


def test_demo_feedback_with_correction(demo_client: TestClient) -> None:
    """Corrections should be stored for retraining export."""
    chat_resp = demo_client.post(
        "/chat",
        json={"session_id": "demo-correction-001", "message": "track my package"},
    )
    conv_id = chat_resp.json()["conversation_id"]

    fb_resp = demo_client.post(
        "/feedback",
        json={
            "conversation_id": conv_id,
            "rating": 2,
            "corrected_intent": "order_status",
            "comment": "Should have detected order tracking intent",
        },
    )
    assert fb_resp.status_code == 200

    rt_resp = demo_client.post("/admin/retraining-preview")
    assert rt_resp.json()["example_count"] == 1


def test_demo_multi_turn_session(demo_client: TestClient) -> None:
    """Two turns in the same session increment turn_number sequentially."""
    sid = "demo-multi-001"
    demo_client.post("/chat", json={"session_id": sid, "message": "hi"})
    resp2 = demo_client.post("/chat", json={"session_id": sid, "message": "where is my order?"})
    assert resp2.json()["turn_number"] == 2


def test_demo_session_inspection(demo_client: TestClient) -> None:
    sid = "demo-inspect-001"
    demo_client.post("/chat", json={"session_id": sid, "message": "hello"})
    sess_resp = demo_client.get(f"/sessions/{sid}")
    assert sess_resp.status_code == 200
    data = sess_resp.json()
    assert data["session_id"] == sid
    assert data["turn_count"] == 1
    assert len(data["history"]) == 1
