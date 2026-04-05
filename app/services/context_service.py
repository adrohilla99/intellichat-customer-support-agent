"""Manages per-session conversation context for the duration of a chat session.

Sessions are held in memory. This is appropriate for local development and
single-process deployments. For multi-process or distributed deployments,
sessions would need to be stored in Redis or a shared database.
"""

import threading
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SessionContext:
    """In-memory state for a single conversation session.

    Attributes:
        session_id: Unique session identifier.
        turn_count: Number of completed conversation turns.
        previous_intent: The last classified intent (for context continuity).
        slots: Named values collected during slot-filling flows.
        history: List of (user_message, bot_response) tuples.
    """

    session_id: str
    turn_count: int = 0
    previous_intent: Optional[str] = None
    slots: dict[str, str] = field(default_factory=dict)
    history: list[tuple[str, str]] = field(default_factory=list)

    def add_turn(self, intent: str, user_message: str, bot_response: str) -> None:
        """Record a completed conversation turn."""
        self.previous_intent = intent
        self.turn_count += 1
        self.history.append((user_message, bot_response))

    def set_slot(self, name: str, value: str) -> None:
        """Store a collected slot value."""
        self.slots[name] = value

    def get_slot(self, name: str) -> Optional[str]:
        """Retrieve a slot value, or None if not yet collected."""
        return self.slots.get(name)

    def reset(self) -> None:
        """Clear all context state (intent, slots, history, turn count)."""
        self.turn_count = 0
        self.previous_intent = None
        self.slots = {}
        self.history = []


class ContextService:
    """Thread-safe in-memory session store.

    Provides get-or-create semantics so callers don't need to check
    for session existence before accessing context.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, SessionContext] = {}
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str) -> SessionContext:
        """Return the existing session or create a new one."""
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = SessionContext(session_id=session_id)
            return self._sessions[session_id]

    def session_exists(self, session_id: str) -> bool:
        """Return True if a session with this ID exists."""
        with self._lock:
            return session_id in self._sessions

    def delete_session(self, session_id: str) -> None:
        """Remove a session from the store."""
        with self._lock:
            self._sessions.pop(session_id, None)

    def active_session_count(self) -> int:
        """Return the number of active sessions."""
        with self._lock:
            return len(self._sessions)
