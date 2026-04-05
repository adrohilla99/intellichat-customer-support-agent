"""Domain constants used across the IntelliChat application."""

# Intents supported by the classifier
SUPPORTED_INTENTS = [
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
]

# Intents that require slot collection before responding
SLOT_COLLECTING_INTENTS = {
    "order_status",
    "refund_request",
    "cancel_order",
    "account_access",
}

# Intents that should always suggest human handoff
ESCALATION_INTENTS = {"escalation_request", "human_handoff", "complaint"}

FALLBACK_INTENT = "fallback"
