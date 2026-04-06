"""Tests for application configuration loading."""

from app.core.config import Settings, get_settings


def test_settings_defaults() -> None:
    s = Settings()
    assert s.app_name == "IntelliChat"
    assert s.confidence_high_threshold == 0.75
    assert s.confidence_mid_threshold == 0.45
    assert s.max_sequence_length == 50


def test_get_settings_returns_singleton() -> None:
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2


def test_supported_intents_list() -> None:
    from app.core.constants import FALLBACK_INTENT, SUPPORTED_INTENTS

    assert "greeting" in SUPPORTED_INTENTS
    assert "order_status" in SUPPORTED_INTENTS
    assert FALLBACK_INTENT in SUPPORTED_INTENTS
    assert len(SUPPORTED_INTENTS) >= 15
