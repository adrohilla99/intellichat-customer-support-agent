# Intent Dataset

The intent dataset lives at `app/ml/datasets/intents.json`. It defines the set of conversational intents that IntelliChat can recognize, along with training patterns and response templates.

## Schema

Each entry in `intents` follows this structure:

```json
{
  "tag": "order_status",
  "patterns": ["Where is my order?", "..."],
  "responses": ["I can help check your order. What's your order number?", "..."],
  "slots": ["order_number"]
}
```

- **tag**: Unique identifier matching `SUPPORTED_INTENTS` in `app/core/constants.py`
- **patterns**: Training examples the classifier learns from. More variety = better generalization.
- **responses**: Response templates selected at runtime. Multiple options allow variation.
- **slots** (optional): Named slots the conversation layer will collect before giving a complete answer.

## Design Notes

The dataset contains 19 intents covering the main categories of first-line customer support. Pattern counts are kept at 8–10 per intent to keep training lightweight while providing enough variety.

Slot-collecting intents (`order_status`, `refund_request`, `cancel_order`, `account_access`) have a `slots` field. The conversation layer inspects this field to know when to ask for more information before generating a final response.

## Extending the Dataset

To add new patterns: add them to the `patterns` list under the relevant intent. After any changes, run:

```bash
python scripts/validate_dataset.py
python scripts/train_model.py
```

To add a new intent: add an entry to `intents` and add the tag to `SUPPORTED_INTENTS` in `constants.py`.
