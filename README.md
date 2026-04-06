# IntelliChat

A first-line customer support chatbot that classifies user intent locally using a TensorFlow text classifier, then routes responses through a context-aware conversation layer.

No external LLM APIs. The intent classifier runs entirely from a local trained artifact. Confidence thresholds determine whether the bot answers directly, asks a clarifying question, or suggests human handoff.

## Status

Under active development. See [BRANCHING.md](docs/branching_strategy.md) for the development workflow.

## Quick start

```bash
pip install -e ".[dev]"
make download-nltk
make train
make serve
```

Full setup instructions will be added as features land.

## Running the Demo

First start the API backend:

```bash
make serve
```

In a separate terminal, launch the Streamlit interface:

```bash
streamlit run demo/streamlit_app.py
```

Open http://localhost:8501 in your browser.

The demo connects to the FastAPI backend at `localhost:8000`. Each message is classified by the local intent model. The sidebar shows your session ID, API status, and example prompts to try. After each bot response, you can expand the feedback panel to rate the answer and optionally provide a corrected intent — those corrections are stored and can be exported for retraining.
