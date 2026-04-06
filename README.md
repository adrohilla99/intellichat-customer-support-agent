# IntelliChat

A first-line customer support chatbot that classifies user intent locally using a TensorFlow text classifier, then routes responses through a context-aware conversation layer.

No external LLM APIs. The intent classifier runs from a local trained artifact. Confidence thresholds determine whether the bot answers directly, asks a clarifying question, or suggests human handoff.

## Features

- **Intent classification**: Bidirectional GRU model across 19 support intents
- **Confidence routing**: Three tiers — direct answer, clarifying question, fallback/handoff
- **Slot collection**: Asks for missing info before responding (order number, refund reason, issue type)
- **Session context**: Tracks conversation state per session in memory
- **Feedback capture**: Users can rate responses and correct misclassified intents
- **Retraining export**: Corrected examples are stored and exportable as dataset augmentation
- **FastAPI backend**: REST API with Pydantic validation and SQLite persistence
- **Streamlit demo**: Local chat interface connecting to the API

## Architecture

```
User message → FastAPI /chat
    → IntentPredictor (TF model) → ConfidenceRouter
    → ContextService (session state)
    → ResponseOrchestrator (slot filling + template selection)
    → SQLite (conversation log)
```

See [docs/architecture.md](docs/architecture.md) for a detailed breakdown.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML model | TensorFlow / Keras (BiGRU + TextVectorization) |
| NLP preprocessing | NLTK (tokenization, lemmatization) |
| API | FastAPI + Uvicorn |
| Database | SQLite + SQLAlchemy |
| Schemas | Pydantic v2 |
| Demo UI | Streamlit |
| Testing | Pytest + coverage |
| Linting | Ruff + Black |
| Type checking | MyPy |
| CI | GitHub Actions |

## Setup

```bash
git clone https://github.com/adrohilla99/intellichat-customer-support-agent
cd intellichat-customer-support-agent

pip install -e ".[dev]"
python scripts/download_nltk_data.py
```

Copy the example environment file:
```bash
cp .env.example .env
```

## Training the Model

```bash
python scripts/train_model.py
```

This trains a BiGRU intent classifier on the 19-intent dataset and saves artifacts to `app/ml/artifacts/`. Training takes 1–3 minutes on CPU. EarlyStopping typically exits well before the 40-epoch limit.

To evaluate the trained model:
```bash
python scripts/evaluate_model.py
```

## Running the API

```bash
make serve
# or
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API requires a trained artifact in `app/ml/artifacts/`. Run training first.

Interactive docs: http://localhost:8000/docs

## Running the Demo

Start the API, then in a separate terminal:

```bash
streamlit run demo/streamlit_app.py
```

Open http://localhost:8501. The sidebar shows your session ID and API connection status. After each bot response, expand the feedback panel to rate the answer.

Example messages to try:
- "Where is my order?"
- "I want a refund"
- "My item arrived damaged"
- "I can't log into my account"
- "I want to speak to a manager"

## Testing

```bash
# Run all tests
make test

# With coverage report
make test-cov

# Specific suites
pytest tests/unit -q
pytest tests/integration -q
pytest tests/e2e -q    # requires trained artifact
```

The e2e suite uses a mocked predictor so it runs without a trained artifact. The model integration test (`test_predictor_loads_from_valid_artifacts`) is skipped when no artifact is present.

## API Examples

**Chat**
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "user-001", "message": "Where is my order?"}'
```

**Submit feedback with correction**
```bash
curl -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "conversation_id": 5,
    "rating": 2,
    "corrected_intent": "order_status",
    "comment": "Should have asked for order number"
  }'
```

**Get session history**
```bash
curl http://localhost:8000/sessions/user-001
```

## Feedback Loop

1. Users chat with the bot and rate responses (1–5 stars)
2. If the intent was misclassified, they can set `corrected_intent`
3. Corrections accumulate in the SQLite database
4. Export for retraining: `python scripts/export_retraining_data.py`
5. Review `app/ml/datasets/retraining_export.json` and merge validated examples into `intents.json`
6. Re-run `python scripts/train_model.py` to update the model

## Project Structure

```
app/
  api/routes/        # FastAPI route handlers
  core/              # Config, logging, constants, exceptions
  db/                # SQLAlchemy models, session factory, repositories
  ml/
    datasets/        # intents.json training data and validator
    preprocessing/   # TextCleaner, TextNormalizer (NLTK)
    training/        # DatasetBuilder, train.py, evaluate.py, predict.py
    models/          # Keras model factory
    artifacts/       # Trained model files (gitignored)
  schemas/           # Pydantic request/response types
  services/          # ChatService, ContextService, ResponseOrchestrator, FeedbackService
  main.py            # FastAPI app factory
demo/                # Streamlit interface
scripts/             # CLI utilities (training, evaluation, NLTK, export)
tests/               # unit/, integration/, e2e/
docs/                # Architecture, API, ML pipeline, branching, TDD guides
```

## Limitations

- **Small dataset**: ~170 training examples across 19 classes. The model handles common phrasings but will misclassify unusual input. Confidence thresholds mitigate this by routing uncertain predictions to fallback.
- **In-memory sessions**: Sessions are lost on server restart. Not suitable for multi-process deployments without a shared session store.
- **No entity extraction**: Order numbers are extracted via regex only. There is no NER.
- **English only**: The preprocessing pipeline is English-language specific.
- **Single-label**: Each message maps to one intent. Multi-intent handling is not implemented.

## Future Improvements

- Augment dataset with real support message samples
- Add per-intent slot schemas with validation
- Move session storage to Redis for multi-process support
- Add confidence calibration for better threshold tuning
- Integrate a lightweight entity recogniser for order IDs and emails
- Add a retraining automation step to the CI pipeline
