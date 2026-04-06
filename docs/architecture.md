# Architecture

IntelliChat is a single-process Python application with a layered architecture. The layers are intentionally separated so each can be tested independently.

```
User message
    │
    ▼
FastAPI (app/main.py)
    │
    ├── POST /chat
    │       │
    │       ▼
    │   ChatService.handle_turn()
    │       │
    │       ├── IntentPredictor.predict()        ← TF model inference
    │       │       │
    │       │       └── ConfidenceRouter.route() ← threshold decision
    │       │
    │       ├── ContextService.get_or_create()   ← in-memory session state
    │       │
    │       └── ResponseOrchestrator.respond()   ← slot filling + response selection
    │               │
    │               └── intents.json templates
    │
    ├── POST /feedback → FeedbackService → SQLite
    ├── GET  /sessions/{id} → ContextService
    ├── GET  /model/info → metadata.json
    └── POST /admin/retraining-preview → FeedbackRepository
```

## Key Design Decisions

**Factory pattern for the FastAPI app.** `create_app(predictor_override=...)` lets tests inject a mock predictor without loading TensorFlow artifacts. This keeps test startup fast and removes the dependency on a trained model being present.

**TextVectorization inside the model.** The `TextVectorization` layer is part of the Keras graph, not a separate preprocessing step. This means the saved `.keras` artifact is fully self-contained — it receives raw strings and returns class probabilities. No external tokenizer state needs to be managed or versioned separately.

**In-memory session store.** Sessions are held in a Python dict in `ContextService`. This is appropriate for local development and single-process deployments. The tradeoff is that sessions are lost on restart. For a production deployment serving multiple processes, sessions would need to move to Redis or a shared database.

**SQLite for persistence.** Conversation history and feedback are stored in SQLite via SQLAlchemy. SQLite is adequate for local use and avoids the operational overhead of running a database server. The connection string is configured via `DATABASE_URL` so swapping to PostgreSQL only requires changing the env var.

**No external LLM.** All intent classification is done by the local TF model. This makes behavior deterministic, keeps latency low, and removes API cost and availability dependencies. The tradeoff is that the model's knowledge is fixed at training time and requires retraining to improve.

## Module Map

| Module | Responsibility |
|--------|---------------|
| `app/core/` | Config, logging, constants, exceptions |
| `app/ml/preprocessing/` | Text cleaning, tokenization, lemmatization |
| `app/ml/training/` | Dataset building, model training, inference |
| `app/ml/models/` | Keras model factory |
| `app/ml/artifacts/` | Trained model files (gitignored) |
| `app/services/` | Business logic: chat, context, response, feedback |
| `app/db/` | SQLAlchemy models, session factory, repositories |
| `app/schemas/` | Pydantic request/response types |
| `app/api/routes/` | FastAPI route handlers |
| `demo/` | Streamlit UI |
| `scripts/` | Training, evaluation, NLTK download, data export |
| `tests/` | Unit, integration, e2e test suites |
