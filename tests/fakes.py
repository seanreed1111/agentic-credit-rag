"""Fakes and builders for offline tests."""

from __future__ import annotations

from typing import Any

from pydantic import SecretStr
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource

from agentic_credit_rag.settings import Settings

FAKE_KEY = SecretStr("sk-ant-api03-FAKEFAKEFAKE")


class HermeticSettings(Settings):
    """Settings from keyword arguments only, so a developer's shell or .env can't leak in."""

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)


def make_settings(**overrides: Any) -> Settings:
    return HermeticSettings(**overrides)
