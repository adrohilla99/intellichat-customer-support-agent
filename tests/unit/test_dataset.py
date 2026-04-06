"""Tests for the intent dataset structure and integrity."""

import json
import pathlib

DATASET_PATH = pathlib.Path("app/ml/datasets/intents.json")


def load_dataset() -> dict:
    assert DATASET_PATH.exists(), f"Dataset file not found: {DATASET_PATH}"
    with DATASET_PATH.open() as f:
        return json.load(f)


def test_dataset_file_exists() -> None:
    assert DATASET_PATH.exists()


def test_dataset_has_intents_key() -> None:
    data = load_dataset()
    assert "intents" in data


def test_all_intents_have_required_fields() -> None:
    data = load_dataset()
    for intent in data["intents"]:
        assert "tag" in intent, f"Intent missing 'tag': {intent}"
        assert "patterns" in intent, f"Intent missing 'patterns': {intent}"
        assert "responses" in intent, f"Intent missing 'responses': {intent}"


def test_all_patterns_non_empty() -> None:
    data = load_dataset()
    for intent in data["intents"]:
        assert len(intent["patterns"]) >= 3, f"Intent '{intent['tag']}' has fewer than 3 patterns"


def test_all_responses_non_empty() -> None:
    data = load_dataset()
    for intent in data["intents"]:
        assert len(intent["responses"]) >= 2, f"Intent '{intent['tag']}' has fewer than 2 responses"


def test_no_duplicate_tags() -> None:
    data = load_dataset()
    tags = [i["tag"] for i in data["intents"]]
    assert len(tags) == len(set(tags)), "Duplicate intent tags found"


def test_required_intents_present() -> None:
    data = load_dataset()
    tags = {i["tag"] for i in data["intents"]}
    required = {
        "greeting",
        "goodbye",
        "thanks",
        "order_status",
        "refund_request",
        "return_policy",
        "cancel_order",
        "shipping_delay",
        "damaged_item",
        "payment_issue",
        "account_access",
        "password_reset",
        "product_info",
        "pricing_query",
        "escalation_request",
        "complaint",
        "store_hours",
        "human_handoff",
        "fallback",
    }
    missing = required - tags
    assert not missing, f"Missing intents: {missing}"


def test_patterns_are_strings() -> None:
    data = load_dataset()
    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            assert isinstance(
                pattern, str
            ), f"Pattern in '{intent['tag']}' is not a string: {pattern}"
