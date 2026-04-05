"""Tests for inference wrapper and confidence threshold routing."""

import pathlib
import pytest

from app.core.config import Settings
from app.core.exceptions import ArtifactLoadError, IntentClassifierNotLoadedError


class TestPredictionResult:
    def test_prediction_result_has_expected_fields(self) -> None:
        from app.ml.training.predict import PredictionResult
        result = PredictionResult(
            intent="greeting",
            confidence=0.95,
            routing="direct_answer",
            all_scores={"greeting": 0.95, "fallback": 0.05},
        )
        assert result.intent == "greeting"
        assert result.confidence == 0.95
        assert result.routing == "direct_answer"


class TestConfidenceRouter:
    def test_high_confidence_routes_to_direct_answer(self) -> None:
        from app.ml.training.predict import ConfidenceRouter
        router = ConfidenceRouter(high_threshold=0.75, mid_threshold=0.45)
        routing = router.route(0.90)
        assert routing == "direct_answer"

    def test_mid_confidence_routes_to_clarify(self) -> None:
        from app.ml.training.predict import ConfidenceRouter
        router = ConfidenceRouter(high_threshold=0.75, mid_threshold=0.45)
        routing = router.route(0.60)
        assert routing == "clarifying_question"

    def test_low_confidence_routes_to_fallback(self) -> None:
        from app.ml.training.predict import ConfidenceRouter
        router = ConfidenceRouter(high_threshold=0.75, mid_threshold=0.45)
        routing = router.route(0.20)
        assert routing == "fallback"

    def test_boundary_at_high_threshold(self) -> None:
        from app.ml.training.predict import ConfidenceRouter
        router = ConfidenceRouter(high_threshold=0.75, mid_threshold=0.45)
        assert router.route(0.75) == "direct_answer"
        assert router.route(0.74) == "clarifying_question"

    def test_boundary_at_mid_threshold(self) -> None:
        from app.ml.training.predict import ConfidenceRouter
        router = ConfidenceRouter(high_threshold=0.75, mid_threshold=0.45)
        assert router.route(0.45) == "clarifying_question"
        assert router.route(0.44) == "fallback"


class TestIntentPredictor:
    def test_predictor_raises_if_not_loaded(self) -> None:
        from app.ml.training.predict import IntentPredictor
        predictor = IntentPredictor(artifacts_dir=pathlib.Path("nonexistent_path"))
        with pytest.raises((IntentClassifierNotLoadedError, FileNotFoundError, Exception)):
            predictor.predict("hello")

    def test_predictor_loads_from_valid_artifacts(self) -> None:
        """Integration test: requires trained artifacts to exist."""
        from app.ml.training.predict import IntentPredictor
        artifacts_dir = pathlib.Path("app/ml/artifacts")
        if not (artifacts_dir / "intent_classifier.keras").exists():
            pytest.skip("Trained artifact not available")
        predictor = IntentPredictor(artifacts_dir=artifacts_dir)
        predictor.load()
        result = predictor.predict("hello")
        assert result.intent in ["greeting", "fallback", "thanks"]  # reasonable for "hello"
        assert 0.0 <= result.confidence <= 1.0
        assert result.routing in ["direct_answer", "clarifying_question", "fallback"]
