"""Inference wrapper for the trained intent classifier.

Provides:
- PredictionResult dataclass
- ConfidenceRouter for threshold-based routing decisions
- IntentPredictor for loading artifacts and running predictions
"""

import pathlib
from dataclasses import dataclass, field

import numpy as np

from app.core.config import get_settings
from app.core.exceptions import ArtifactLoadError, IntentClassifierNotLoadedError
from app.ml.utils.serialization import load_label_map, load_metadata


@dataclass
class PredictionResult:
    """Structured output from a single intent prediction.

    Attributes:
        intent: Top predicted intent tag.
        confidence: Softmax probability for the top intent (0.0-1.0).
        routing: One of 'direct_answer', 'clarifying_question', 'fallback'.
        all_scores: Full intent -> confidence mapping (sorted descending).
    """

    intent: str
    confidence: float
    routing: str
    all_scores: dict[str, float] = field(default_factory=dict)


class ConfidenceRouter:
    """Maps a confidence score to a response routing decision.

    Three tiers:
    - >= high_threshold: direct_answer (model is confident)
    - >= mid_threshold:  clarifying_question (uncertain, ask for more info)
    - <  mid_threshold:  fallback (too uncertain to answer, suggest handoff)
    """

    def __init__(self, high_threshold: float = 0.75, mid_threshold: float = 0.45) -> None:
        self.high_threshold = high_threshold
        self.mid_threshold = mid_threshold

    def route(self, confidence: float) -> str:
        """Return routing decision string for a given confidence value."""
        if confidence >= self.high_threshold:
            return "direct_answer"
        if confidence >= self.mid_threshold:
            return "clarifying_question"
        return "fallback"


class IntentPredictor:
    """Loads a trained Keras artifact and runs intent inference.

    Designed to be instantiated once and reused. Call load() before predict().

    Args:
        artifacts_dir: Directory containing intent_classifier.keras,
                       label_map.json, and metadata.json.
    """

    def __init__(self, artifacts_dir: pathlib.Path | None = None) -> None:
        settings = get_settings()
        self._artifacts_dir = artifacts_dir or pathlib.Path(settings.model_artifacts_dir)
        self._model = None
        self._label_map: dict[str, int] = {}
        self._index_to_label: dict[int, str] = {}
        self._router = ConfidenceRouter(
            high_threshold=settings.confidence_high_threshold,
            mid_threshold=settings.confidence_mid_threshold,
        )

    def load(self) -> None:
        """Load model artifact and label map from disk.

        Raises:
            ArtifactLoadError: if required files are missing.
        """
        import tensorflow as tf

        model_path = self._artifacts_dir / "intent_classifier.keras"
        if not model_path.exists():
            raise ArtifactLoadError(f"Model artifact not found: {model_path}")

        try:
            self._model = tf.keras.models.load_model(str(model_path))
        except Exception as exc:
            raise ArtifactLoadError(f"Failed to load model: {exc}") from exc

        self._label_map = load_label_map(self._artifacts_dir)
        self._index_to_label = {v: k for k, v in self._label_map.items()}

    def predict(self, text: str) -> PredictionResult:
        """Run inference on a single input string.

        Args:
            text: Raw user message (preprocessing happens inside the model).

        Returns:
            PredictionResult with intent, confidence, routing, and full scores.

        Raises:
            IntentClassifierNotLoadedError: if load() has not been called.
        """
        if self._model is None:
            raise IntentClassifierNotLoadedError(
                "Call IntentPredictor.load() before predict()"
            )

        import tensorflow as tf

        x = tf.constant([[text]])
        probs = self._model.predict(x, verbose=0)[0]

        top_idx = int(probs.argmax())
        top_conf = float(probs[top_idx])
        top_intent = self._index_to_label.get(top_idx, "fallback")

        all_scores = {
            self._index_to_label.get(i, str(i)): round(float(p), 4)
            for i, p in enumerate(probs)
        }

        routing = self._router.route(top_conf)

        return PredictionResult(
            intent=top_intent,
            confidence=top_conf,
            routing=routing,
            all_scores=all_scores,
        )
