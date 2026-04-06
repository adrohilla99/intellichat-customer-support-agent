"""Integration tests for FastAPI routes."""

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def client():
    """Test client with mocked predictor and isolated in-memory DB."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from sqlalchemy.pool import StaticPool

    from app.db.base import Base
    from app.db.session import get_db
    from app.ml.training.predict import PredictionResult

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)

    mock_prediction = PredictionResult(
        intent="greeting",
        confidence=0.92,
        routing="direct_answer",
        all_scores={"greeting": 0.92},
    )
    mock_predictor = MagicMock()
    mock_predictor.predict.return_value = mock_prediction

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


def test_health_endpoint_returns_200(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "app_name" in data


def test_chat_returns_response(client: TestClient) -> None:
    response = client.post("/chat", json={"session_id": "test-sess", "message": "hello"})
    assert response.status_code == 200
    data = response.json()
    assert "response" in data
    assert "intent" in data
    assert "confidence" in data
    assert data["session_id"] == "test-sess"


def test_chat_invalid_request_returns_422(client: TestClient) -> None:
    response = client.post("/chat", json={"session_id": "", "message": "hello"})
    assert response.status_code == 422


def test_chat_missing_message_returns_422(client: TestClient) -> None:
    response = client.post("/chat", json={"session_id": "sess-001"})
    assert response.status_code == 422


def test_feedback_endpoint_saves_feedback(client: TestClient) -> None:
    # First create a conversation
    chat_resp = client.post("/chat", json={"session_id": "fb-sess", "message": "hello"})
    assert chat_resp.status_code == 200
    conv_id = chat_resp.json()["conversation_id"]

    # Submit feedback
    fb_resp = client.post(
        "/feedback",
        json={
            "conversation_id": conv_id,
            "rating": 5,
            "comment": "Great response!",
        },
    )
    assert fb_resp.status_code == 200
    fb_data = fb_resp.json()
    assert fb_data["rating"] == 5
    assert "id" in fb_data


def test_feedback_invalid_rating_returns_422(client: TestClient) -> None:
    response = client.post(
        "/feedback",
        json={
            "conversation_id": 1,
            "rating": 6,
        },
    )
    assert response.status_code == 422


def test_session_endpoint_returns_session_data(client: TestClient) -> None:
    # Create a session by chatting
    client.post("/chat", json={"session_id": "sess-inspect", "message": "hi"})
    response = client.get("/sessions/sess-inspect")
    assert response.status_code == 200
    data = response.json()
    assert data["session_id"] == "sess-inspect"
    assert data["turn_count"] == 1


def test_session_not_found_returns_404(client: TestClient) -> None:
    response = client.get("/sessions/nonexistent-session-xyz")
    assert response.status_code == 404


def test_model_info_endpoint(client: TestClient) -> None:
    response = client.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert "architecture" in data or "num_classes" in data or "status" in data


def test_low_confidence_chat_returns_fallback_routing(client: TestClient) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from sqlalchemy.pool import StaticPool

    from app.db.base import Base
    from app.db.session import get_db
    from app.ml.training.predict import PredictionResult

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)

    mock_low = PredictionResult(
        intent="fallback",
        confidence=0.15,
        routing="fallback",
        all_scores={"fallback": 0.15},
    )
    mock_predictor = MagicMock()
    mock_predictor.predict.return_value = mock_low

    from app.main import create_app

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

    from fastapi.testclient import TestClient

    low_client = TestClient(app)

    response = low_client.post("/chat", json={"session_id": "low-sess", "message": "asdfgh"})
    assert response.status_code == 200
    assert response.json()["routing"] == "fallback"


def test_retraining_preview_endpoint(client: TestClient) -> None:
    response = client.post("/admin/retraining-preview")
    assert response.status_code == 200
    data = response.json()
    assert "example_count" in data
    assert "examples" in data
