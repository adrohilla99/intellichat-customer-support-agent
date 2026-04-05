"""Logging configuration for IntelliChat."""

import logging
import sys
from typing import Optional

from app.core.config import get_settings


def configure_logging(level: Optional[str] = None) -> None:
    """Set up root logger with a consistent format.

    Args:
        level: Log level string. Defaults to settings.log_level.
    """
    settings = get_settings()
    effective_level = level or settings.log_level

    logging.basicConfig(
        level=getattr(logging, effective_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )
