"""Fakes and builders for offline tests."""

from __future__ import annotations

from typing import Any

from credit_agreement_rag.evalset import AnswerType, EvalQuestion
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


def make_question(
    qid: str, question: str, *, quote: str, answer: str = "", answer_type: AnswerType = "static"
) -> EvalQuestion:
    return EvalQuestion(
        id=qid,
        question=question,
        answer=answer,
        difficulty="EASY",
        answer_type=answer_type,
        citation_document="Sixteenth Amendment",
        citation_date=None,
        citation_section=None,
        verbatim_quote=quote,
        changed_across_amendments=answer_type == "changed",
        expected_doc_ids=[] if answer_type == "not_in_docs" else ["a16"],
    )
