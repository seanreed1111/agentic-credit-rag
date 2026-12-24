"""Where the Claude API key comes from.

Code that needs the key asks an ``ApiKeyProvider``, so a keyring, a secret manager or a test
fake can be plugged in without touching the agent.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import SecretStr

from agentic_credit_rag.settings import Settings


class ApiKeyProvider(Protocol):
    """Supplies the Claude API key, or ``None`` to use the bundled CLI's own login."""

    def api_key(self) -> SecretStr | None: ...


class SettingsKeyProvider:
    """The key from ``Settings`` (``ANTHROPIC_API_KEY`` or ``.env``)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def api_key(self) -> SecretStr | None:
        return self._settings.anthropic_api_key


class StaticKeyProvider:
    """A key you already hold, for example one fetched from a secret manager."""

    def __init__(self, key: SecretStr) -> None:
        self._key = key

    def api_key(self) -> SecretStr | None:
        return self._key
