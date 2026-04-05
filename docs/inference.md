# Inference and Confidence Thresholds

The intent classifier outputs a softmax probability vector over all 19 intents. The highest probability class is the predicted intent. The value of that probability determines how the system responds.

## Threshold Configuration

Default thresholds (configurable via environment variables):

| Threshold | Default | Behavior |
|-----------|---------|----------|
| `CONFIDENCE_HIGH_THRESHOLD` | 0.75 | Model answers directly |
| `CONFIDENCE_MID_THRESHOLD` | 0.45 | Model asks a clarifying question |
| Below mid | -- | Safe fallback / suggest human handoff |

These values were chosen empirically on the training dataset. With 19 intents and ~8-10 patterns each (~170 training examples), the classifier tends to be either quite confident or quite uncertain. The 0.75/0.45 split separates those two regimes cleanly.

## Why Not Use External APIs

IntelliChat's intelligence comes from this local TF model rather than an LLM API for several reasons:
- Deterministic behavior (no API latency or rate limits)
- Full control over training data and retraining cycle
- No API cost or dependency on external availability
- Feedback data stays local and feeds directly into retraining

## Extending

To change thresholds, update `.env`:
```
CONFIDENCE_HIGH_THRESHOLD=0.80
CONFIDENCE_MID_THRESHOLD=0.50
```

The `ConfidenceRouter` reads these at instantiation time via `get_settings()`.
