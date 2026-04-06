"""Model info endpoint."""

import pathlib

from fastapi import APIRouter

from app.core.config import get_settings
from app.ml.utils.serialization import load_metadata

router = APIRouter()


@router.get("/model/info")
def model_info() -> dict:
    """Return metadata for the currently loaded model artifact."""
    settings = get_settings()
    artifacts_dir = pathlib.Path(settings.model_artifacts_dir)
    try:
        metadata = load_metadata(artifacts_dir)
        return {"status": "loaded", **metadata}
    except FileNotFoundError:
        return {"status": "no_artifact", "message": "No trained model artifact found."}
