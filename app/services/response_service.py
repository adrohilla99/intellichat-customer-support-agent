"""Response orchestration layer.

Determines what the bot says given:
- The predicted intent and confidence routing
- The current session context
- The raw user message

Response selection pipeline:
1. If routing is 'fallback': return safe fallback message
2. If intent requires slots and they are missing: ask for missing info
3. If escalation/complaint: empathetic response + handoff guidance
4. Otherwise: select a response template for the intent
"""

import random
import pathlib
import json
from typing import Optional

from app.ml.training.predict import PredictionResult
from app.services.context_service import SessionContext
from app.core.constants import SLOT_COLLECTING_INTENTS, ESCALATION_INTENTS, FALLBACK_INTENT

DATASET_PATH = pathlib.Path("app/ml/datasets/intents.json")

SLOT_PROMPTS: dict[str, dict[str, str]] = {
    "order_status": {
        "order_number": "Could you share your order number so I can check the status for you?"
    },
    "refund_request": {
        "order_number": "To process your refund, I'll need your order number. Could you provide it?",
        "refund_reason": "Thanks. Could you briefly describe the reason for your refund request?",
    },
    "cancel_order": {
        "order_number": "I can help with the cancellation. What's your order number?"
    },
    "account_access": {
        "issue_type": (
            "Could you clarify what's happening? For example: are you unable to log in, "
            "is your account locked, or is it a two-factor authentication issue?"
        )
    },
}

CLARIFYING_RESPONSES = [
    "I want to make sure I give you the right help. Could you give me a bit more detail about your issue?",
    "I'm not entirely sure I understood. Could you rephrase or add more context?",
    "Let me make sure I'm addressing the right thing. Could you tell me more about what's going on?",
]

FALLBACK_RESPONSES = [
    (
        "I'm not sure I understood that. I can help with orders, refunds, account issues, "
        "and general product questions. What do you need?"
    ),
    (
        "That's a bit outside my support scope. I specialize in order tracking, returns, "
        "payment issues, and account help. Could you rephrase?"
    ),
    (
        "I didn't catch that clearly. Could you describe what you need help with? "
        "I'm here for order and account support."
    ),
]


class ResponseOrchestrator:
    """Selects the appropriate bot response for a given prediction and context.

    Loads response templates from the intents dataset at initialization.
    Falls back to hardcoded templates if the dataset is unavailable.
    """

    def __init__(self) -> None:
        self._responses: dict[str, list[str]] = {}
        self._load_response_templates()

    def _load_response_templates(self) -> None:
        """Load response templates from intents.json."""
        if not DATASET_PATH.exists():
            return
        with DATASET_PATH.open() as f:
            data = json.load(f)
        for intent in data["intents"]:
            self._responses[intent["tag"]] = intent["responses"]

    def respond(
        self,
        prediction: PredictionResult,
        context: SessionContext,
        user_message: str,
    ) -> str:
        """Select and return the bot response string.

        Args:
            prediction: Output from IntentPredictor.predict().
            context: Current session context.
            user_message: Raw user message (used for slot extraction hints).

        Returns:
            Response string to send to the user.
        """
        # 1. Fallback routing takes priority
        if prediction.routing == "fallback" or prediction.intent == FALLBACK_INTENT:
            return random.choice(FALLBACK_RESPONSES)

        # 2. Clarifying question for medium confidence
        if prediction.routing == "clarifying_question":
            return random.choice(CLARIFYING_RESPONSES)

        intent = prediction.intent

        # 3. Slot collection for intents that need more info
        if intent in SLOT_COLLECTING_INTENTS:
            missing_slot_response = self._check_and_request_slot(intent, context, user_message)
            if missing_slot_response:
                return missing_slot_response

        # 4. Return response template for the intent
        templates = self._responses.get(intent, [])
        if templates:
            response = random.choice(templates)
            # For order_status with slot: inject order number context
            if intent == "order_status":
                order_num = context.get_slot("order_number")
                if order_num:
                    return f"Checking status for order {order_num}. Our records show it is currently being processed. For real-time tracking, please use the tracking link sent to your email."
            return response

        return "I'm here to help. Could you tell me more about your issue?"

    def _check_and_request_slot(
        self,
        intent: str,
        context: SessionContext,
        user_message: str,
    ) -> Optional[str]:
        """Return a slot-request prompt if any required slot is missing.

        Attempts basic extraction before asking: if the user message contains
        an order number pattern (ORD-XXXXX), it auto-fills the slot.

        Returns:
            Prompt string if a slot is missing, None if all slots are filled.
        """
        import re
        order_match = re.search(r"\bORD-\d+\b|\border\s*#?\s*(\d{4,})\b", user_message, re.IGNORECASE)
        if order_match and context.get_slot("order_number") is None:
            order_num = order_match.group(0).replace(" ", "").replace("#", "")
            context.set_slot("order_number", order_num.upper())

        prompts = SLOT_PROMPTS.get(intent, {})
        for slot_name, prompt in prompts.items():
            if context.get_slot(slot_name) is None:
                return prompt
        return None
