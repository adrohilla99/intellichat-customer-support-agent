# API Reference

Base URL: `http://localhost:8000`

Interactive docs at: `http://localhost:8000/docs`

---

## GET /health

Returns application health status.

**Response**
```json
{
  "status": "ok",
  "app_name": "IntelliChat",
  "version": "0.1.0"
}
```

---

## POST /chat

Process a user message and return the bot's response.

**Request**
```json
{
  "session_id": "user-abc123",
  "message": "Where is my order?"
}
```

- `session_id`: 1–64 characters. Create a UUID or reuse an existing one to maintain context.
- `message`: 1–2000 characters.

**Response**
```json
{
  "session_id": "user-abc123",
  "response": "I can check your order status. Could you share your order number?",
  "intent": "order_status",
  "confidence": 0.88,
  "routing": "direct_answer",
  "turn_number": 1,
  "conversation_id": 42
}
```

- `routing`: one of `direct_answer`, `clarifying_question`, `fallback`
- `conversation_id`: use this to submit feedback on this specific turn

---

## POST /feedback

Submit a quality rating for a conversation turn.

**Request**
```json
{
  "conversation_id": 42,
  "rating": 4,
  "corrected_intent": "order_status",
  "corrected_response": "Optional improved response text",
  "comment": "Close but needed more detail"
}
```

- `rating`: 1–5 (required)
- `corrected_intent`, `corrected_response`, `comment`: all optional
- Records with `corrected_intent` are included in retraining exports

**Response**
```json
{
  "id": 7,
  "conversation_id": 42,
  "rating": 4,
  "message": "Feedback recorded. Thank you."
}
```

---

## GET /sessions/{session_id}

Retrieve context and history for an active session.

**Response**
```json
{
  "session_id": "user-abc123",
  "turn_count": 3,
  "previous_intent": "order_status",
  "history": [
    {
      "user_message": "Where is my order?",
      "bot_response": "Could you share your order number?",
      "intent": "order_status",
      "confidence": 0.0
    }
  ]
}
```

Returns `404` if the session_id is not found in the active session store. Sessions persist only for the lifetime of the server process.

---

## GET /model/info

Return metadata about the loaded model artifact.

**Response (artifact loaded)**
```json
{
  "status": "loaded",
  "trained_at": "2024-04-05T14:32:10.123456",
  "num_classes": 19,
  "vocab_size": 3000,
  "max_sequence_length": 50,
  "val_accuracy": 0.5517,
  "test_accuracy": 0.4483,
  "architecture": "TextVectorization + Embedding + BiGRU + Dense"
}
```

**Response (no artifact)**
```json
{
  "status": "no_artifact",
  "message": "No trained model artifact found."
}
```

---

## POST /admin/retraining-preview

Preview feedback records that have a corrected intent, usable for dataset augmentation.

**Response**
```json
{
  "example_count": 3,
  "examples": [
    {
      "user_message": "track my package",
      "original_intent": "account_access",
      "corrected_intent": "order_status",
      "corrected_response": null,
      "rating": 2
    }
  ]
}
```

Returns at most 10 examples. Run `python scripts/export_retraining_data.py` to export all.
