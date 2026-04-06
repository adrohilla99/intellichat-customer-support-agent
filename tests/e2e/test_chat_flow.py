"""End-to-end smoke test for a complete chat interaction.

Simulates a realistic support session: greeting, order status inquiry
with slot collection, feedback submission, and session inspection.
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


def make_predictor(intent: str, confidence: float, routing: str) -> MagicMock:
    pred = MagicMock()
    pred.predict.return_value = PredictionResult(
        intent=intent,
        confidence=confidence,
        routing=routing,
        all_scores={intent: confidence},
    )
    return pred


@pytest.fixture
def e2e_client():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)

    # Predictor that returns order_status intent
    mock_predictor = make_predictor("order_status", 0.89, "direct_answer")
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


def test_full_support_session(e2e_client: TestClient) -> None:
    """Simulate: ask about order -> slot prompt -> provide order number -> feedback."""
    sid = "e2e-session-001"

    # Turn 1: Ask about order — should prompt for order number
    r1 = e2e_client.post("/chat", json={"session_id": sid, "message": "where is my order?"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["intent"] == "order_status"
    assert d1["turn_number"] == 1
    conv_id_1 = d1["conversation_id"]
    assert "order number" in d1["response"].lower() or "order #" in d1["response"].lower()

    # Turn 2: Provide order number — slot should be filled
    r2 = e2e_client.post("/chat", json={"session_id": sid, "message": "ORD-99887"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["turn_number"] == 2

    # Session inspection
    sess_r = e2e_client.get(f"/sessions/{sid}")
    assert sess_r.status_code == 200
    sess_data = sess_r.json()
    assert sess_data["turn_count"] == 2
    assert sess_data["previous_intent"] == "order_status"

    # Feedback on first turn
    fb_r = e2e_client.post(
        "/feedback",
        json={
            "conversation_id": conv_id_1,
            "rating": 4,
            "comment": "Helpful but I had to provide the order number.",
        },
    )
    assert fb_r.status_code == 200
    assert fb_r.json()["rating"] == 4

    # Retraining preview (should show 0 corrections since no corrected_intent)
    rt_r = e2e_client.post("/admin/retraining-preview")
    assert rt_r.status_code == 200
    assert rt_r.json()["example_count"] == 0
