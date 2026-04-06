# ML Pipeline

## Overview

IntelliChat's intent classifier is a lightweight text classification model trained on a synthetic support dataset. It processes raw string input and outputs a probability distribution over 19 intents.

## Architecture

```
Raw string input
    │
    ▼
TextVectorization (vocab_size=3000, max_len=50)
    │
    ▼
Embedding (dim=64, mask_zero=True)
    │
    ▼
Bidirectional GRU (64 units, dropout=0.3)
    │
    ▼
Dense (64, relu)
    │
    ▼
Dropout (0.3)
    │
    ▼
Dense (19, softmax) → class probabilities
```

The `TextVectorization` layer is adapted on training data during training and saved inside the `.keras` artifact. At inference time, raw strings go directly into the model.

## Dataset

- 19 intent classes
- 8–10 training patterns per intent (synthetic, manually written)
- ~170 total examples after preprocessing
- 70/15/15 train/val/test split (stratified)

This is a small dataset. The model generalises reasonably for common phrasings but will misclassify unusual or ambiguous input. The confidence threshold system handles this: uncertain predictions route to clarifying questions or fallback rather than giving a wrong confident answer.

## Training

```bash
python scripts/train_model.py
```

Training uses:
- Adam optimizer
- Sparse categorical crossentropy
- EarlyStopping (patience=5, monitors val_loss)
- ModelCheckpoint (saves best val_accuracy)
- 40 max epochs (typically stops earlier)

Seeds are fixed (RANDOM_SEED=42) for reproducibility.

## Artifacts

After training, three files are written to `app/ml/artifacts/`:

| File | Contents |
|------|----------|
| `intent_classifier.keras` | Full Keras model with vectorization layer |
| `label_map.json` | `{"intent_tag": class_index, ...}` |
| `metadata.json` | Training timestamp, accuracy, architecture info |

These files are gitignored. The model must be trained locally before serving.

## Inference and Thresholds

`IntentPredictor` loads the artifact once at startup. Each prediction:
1. Feeds the raw string through the model
2. Takes the argmax of the softmax output
3. Passes the confidence to `ConfidenceRouter`

Routing decisions:
- `confidence >= 0.75` → `direct_answer`
- `confidence >= 0.45` → `clarifying_question`
- `confidence < 0.45` → `fallback`

## Evaluation

```bash
python scripts/evaluate_model.py
```

Prints per-class accuracy from the full dataset. With ~170 examples across 19 classes, expect high variance in per-class results.

## Retraining from Feedback

When users submit feedback with a corrected intent, those examples accumulate in the database. To export them:

```bash
python scripts/export_retraining_data.py
```

The export file can be reviewed and merged into `intents.json` to augment training data for the next training run.

## Limitations

- Small dataset size limits generalisation to novel phrasings
- No handling of multi-intent messages
- No entity extraction beyond simple regex for order numbers
- Retraining requires a full re-run (no online learning)
