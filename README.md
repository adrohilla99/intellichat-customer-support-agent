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
