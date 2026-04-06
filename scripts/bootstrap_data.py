"""Initialize the database and seed it with a minimal example session.

Run this once after a clean install to verify the database and API are working:

    python scripts/bootstrap_data.py

This creates the DB tables and inserts one sample conversation turn so you can
verify that session retrieval and feedback submission work before running the UI.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from app.db.session import get_db_context, init_db
from app.db.repositories.conversation_repository import ConversationRepository
from app.db.repositories.feedback_repository import FeedbackRepository


def main() -> None:
    init_db()
    print("Database initialized.")

    with get_db_context() as session:
        conv_repo = ConversationRepository(session)
        conv = conv_repo.save(
            session_id="bootstrap-session",
            user_message="Hello, this is a test message.",
            bot_response="Hello! I am IntelliChat. How can I help you today?",
            intent="greeting",
            confidence=0.95,
            routing="direct_answer",
        )
        print(f"Sample conversation created: id={conv.id}")

        fb_repo = FeedbackRepository(session)
        fb = fb_repo.save(
            conversation_id=conv.id,
            rating=5,
            corrected_intent=None,
            corrected_response=None,
            comment="Bootstrap test feedback",
        )
        print(f"Sample feedback created: id={fb.id}")

    print("Bootstrap complete. Run 'make serve' to start the API.")


if __name__ == "__main__":
    main()
