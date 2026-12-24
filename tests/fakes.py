"""Fakes and builders for offline tests."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    Message,
    ResultMessage,
    ToolUseBlock,
)
from credit_agreement_rag.evalset import AnswerType, EvalQuestion
from mcp import Client
from pydantic import SecretStr
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource

from agentic_credit_rag.protocols import AgentSession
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


# --- a scripted agent ---------------------------------------------------------------------

SEARCH = "mcp__credit__search_chunks"


def calls(name: str, **args: Any) -> AssistantMessage:
    """The model asks for one tool call."""
    return AssistantMessage(
        content=[ToolUseBlock(id="toolu_1", name=name, input=args)], model="claude-opus-5-5"
    )


def ends(subtype: str = "success", **fields: Any) -> ResultMessage:
    """The run ends. Pass structured_output, is_error, errors and so on."""
    values: dict[str, Any] = {
        "subtype": subtype,
        "duration_ms": 1500,
        "duration_api_ms": 1200,
        "is_error": subtype != "success",
        "num_turns": 3,
        "session_id": "session-1",
        "total_cost_usd": 0.02,
        **fields,
    }
    return ResultMessage(**values)


def answers(answer: str, *citations: str, not_in_documents: bool = False) -> ResultMessage:
    return ends(
        structured_output={
            "answer": answer,
            "citations": list(citations),
            "not_in_documents": not_in_documents,
        }
    )


class _FakeSession:
    def __init__(self, runner: FakeRunner, options: ClaudeAgentOptions) -> None:
        self._runner = runner
        self._options = options

    async def send(self, prompt: str) -> AsyncIterator[Message]:
        for step in self._runner.scripts[prompt]:
            if isinstance(step, Exception):
                raise step
            yield step
            if isinstance(step, AssistantMessage):
                await self._run_tools(step)

    async def _run_tools(self, message: AssistantMessage) -> None:
        servers = self._options.mcp_servers
        assert isinstance(servers, dict)
        config: Any = servers["credit"]
        for block in message.content:
            if isinstance(block, ToolUseBlock) and block.name.startswith("mcp__credit__"):
                async with Client(config["instance"]) as client:
                    await client.call_tool(block.name.rsplit("__", 1)[-1], block.input)


class FakeRunner:
    """An ``AgentRunner`` with a scripted model. Its tool calls run for real, on the server in
    the options, so the evidence log fills up as it would in a live run.

    ``scripts`` maps each question to its steps: SDK messages, or an exception to raise.
    """

    def __init__(self, scripts: Mapping[str, Sequence[Message | Exception]]) -> None:
        self.scripts = scripts
        self.options: list[ClaudeAgentOptions] = []

    @asynccontextmanager
    async def session(self, options: ClaudeAgentOptions) -> AsyncGenerator[AgentSession]:
        self.options.append(options)
        yield _FakeSession(self, options)
