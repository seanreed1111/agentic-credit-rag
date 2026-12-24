"""The options are the agent's permissions, so each one is pinned here."""

from __future__ import annotations

from typing import Any

from claude_agent_sdk import ClaudeAgentOptions, HookContext

from agentic_credit_rag.evidence import EvidenceLog
from agentic_credit_rag.keys import ApiKeyProvider, SettingsKeyProvider, StaticKeyProvider
from agentic_credit_rag.models import Answer
from agentic_credit_rag.options import build_options, make_trace_hooks
from agentic_credit_rag.settings import Settings
from agentic_credit_rag.tools import make_credit_server
from tests.fakes import FAKE_KEY, make_settings


class _Nothing:
    """A retriever and catalog that are never called."""

    async def search(self, *args: Any, **kwargs: Any) -> Any: ...
    def documents(self) -> Any: ...
    def chunk(self, chunk_id: str) -> Any: ...
    def neighbors(self, chunk_id: str, n: int) -> Any: ...


def _options(
    settings: Settings | None = None, keys: ApiKeyProvider | None = None
) -> ClaudeAgentOptions:
    evidence = EvidenceLog()
    server = make_credit_server(_Nothing(), _Nothing(), evidence, default_k=8)
    return build_options(
        settings or make_settings(),
        keys or StaticKeyProvider(FAKE_KEY),
        server,
        make_trace_hooks(evidence),
    )


def test_the_agent_has_only_this_repos_tools() -> None:
    options = _options()
    assert options.tools == []
    assert options.allowed_tools == ["mcp__credit__search_chunks"]
    assert options.permission_mode == "dontAsk"
    assert options.can_use_tool is None
    assert isinstance(options.mcp_servers, dict)
    assert list(options.mcp_servers) == ["credit"]


def test_the_users_own_claude_code_setup_is_ignored() -> None:
    options = _options()
    assert options.setting_sources == []
    assert options.strict_mcp_config is True
    assert options.skills == []
    assert options.verbatim_prompts is True


def test_model_and_limits_come_from_settings() -> None:
    options = _options(make_settings(model="m", effort="low", max_turns=4, max_budget_usd=0.1))
    assert (options.model, options.effort, options.max_turns, options.max_budget_usd) == (
        "m",
        "low",
        4,
        0.1,
    )


def test_the_answer_schema_is_the_baselines() -> None:
    assert _options().output_format == {"type": "json_schema", "schema": Answer.model_json_schema()}


def test_the_key_travels_only_through_env() -> None:
    assert _options().env == {"ANTHROPIC_API_KEY": FAKE_KEY.get_secret_value()}
    assert _options(keys=SettingsKeyProvider(make_settings())).env == {}


async def test_trace_hooks_record_calls_and_decide_nothing() -> None:
    evidence = EvidenceLog()
    hooks = make_trace_hooks(evidence)
    assert set(hooks) == {"PostToolUse", "PostToolUseFailure"}
    for event, extra in (
        ("PostToolUse", {"duration_ms": 12, "agent_id": "agent-1"}),
        ("PostToolUseFailure", {}),
    ):
        matcher = hooks[event][0]
        assert matcher.matcher == "mcp__credit__.*"
        data: Any = {
            "hook_event_name": event,
            "tool_name": "mcp__credit__search_chunks",
            "tool_input": {"query": "x"},
            **extra,
        }
        assert await matcher.hooks[0](data, "toolu_1", HookContext(signal=None)) == {}
    ok, failed = evidence.tool_calls
    assert (ok.duration_ms, ok.agent_id, ok.failed) == (12, "agent-1", False)
    assert (failed.duration_ms, failed.agent_id, failed.failed) == (None, None, True)
