"""CLI script to export correction-based retraining examples from the database."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from app.db.session import get_db_context, init_db
from app.services.retraining_service import RetrainingService


def main() -> None:
    init_db()
    output_path = pathlib.Path("app/ml/datasets/retraining_export.json")

    with get_db_context() as session:
        service = RetrainingService(session)
        result = service.export(output_path)

    print(f"Exported {result['example_count']} retraining examples to {result['output_path']}")


if __name__ == "__main__":
    main()
