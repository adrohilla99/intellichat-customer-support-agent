"""Shared fixtures for the IntelliChat test suite."""

import pytest


@pytest.fixture
def sample_session_id() -> str:
    return "test-session-abc123"
