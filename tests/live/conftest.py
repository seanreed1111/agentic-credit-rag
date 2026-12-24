"""Live tests call Claude and cost money, so they run only when asked for by name."""

from __future__ import annotations

import pytest

from agentic_credit_rag.settings import Settings


@pytest.fixture
def live_settings() -> Settings:
    settings = Settings()
    if not settings.tests_use_live_api:
        pytest.skip("live tests cost money; set ACR_TESTS_USE_LIVE_API=true to run them")
    return settings
