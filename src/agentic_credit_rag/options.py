"""Builds the ``ClaudeAgentOptions`` for one question."""

from __future__ import annotations

from typing import Any

from claude_agent_sdk import (
    ClaudeAgentOptions,
    HookContext,
    HookInput,
    HookMatcher,
    McpSdkServerConfig,
)
from claude_agent_sdk.types import HookEvent, HookJSONOutput

from agentic_credit_rag.evidence import EvidenceLog
from agentic_credit_rag.keys import ApiKeyProvider
from agentic_credit_rag.models import Answer, ToolCallTrace
from agentic_credit_rag.prompts import SYSTEM_PROMPT
from agentic_credit_rag.settings import Settings
from agentic_credit_rag.tools import ALL_TOOLS, SERVER_NAME

Hooks = dict[HookEvent, list[HookMatcher]]


def make_trace_hooks(evidence: EvidenceLog) -> Hooks:
    """Hooks that record every call to this repo's tools. They only watch: they return {}."""

    async def record(
        hook_input: HookInput, tool_use_id: str | None, context: HookContext
    ) -> HookJSONOutput:
        data: dict[str, Any] = dict(hook_input)
        evidence.tool_calls.append(
            ToolCallTrace(
                name=data["tool_name"],
                input=data["tool_input"],
                duration_ms=data.get("duration_ms"),
                agent_id=data.get("agent_id"),
                failed=data["hook_event_name"] == "PostToolUseFailure",
            )
        )
        return {}

    matcher = f"mcp__{SERVER_NAME}__.*"
    # A tool result with is_error set arrives as PostToolUseFailure, not PostToolUse.
    return {
        "PostToolUse": [HookMatcher(matcher=matcher, hooks=[record])],
        "PostToolUseFailure": [HookMatcher(matcher=matcher, hooks=[record])],
    }


def build_options(
    settings: Settings, key_provider: ApiKeyProvider, server: McpSdkServerConfig, hooks: Hooks
) -> ClaudeAgentOptions:
    """An agent that can call this repo's tools and nothing else."""
    key = key_provider.api_key()
    return ClaudeAgentOptions(
        system_prompt=SYSTEM_PROMPT,
        model=settings.model,
        effort=settings.effort,
        max_turns=settings.max_turns,
        max_budget_usd=settings.max_budget_usd,
        # No built-in tools at all: no Bash, Read, Grep or web access. The agent can only call
        # the tools named in allowed_tools; dontAsk denies anything else instead of prompting.
        tools=[],
        allowed_tools=list(ALL_TOOLS),
        permission_mode="dontAsk",
        mcp_servers={SERVER_NAME: server},
        hooks=hooks,
        # A schema dict, never the model class. The SDK validates the final answer against it.
        output_format={"type": "json_schema", "schema": Answer.model_json_schema()},
        # Ignore the user's own Claude Code settings, CLAUDE.md, MCP servers and skills, so
        # everyone who runs this gets the same agent.
        setting_sources=[],
        strict_mcp_config=True,
        skills=[],
        # Send the question as written: "@/some/file" or "/command" in it means nothing.
        verbatim_prompts=True,
        # The key reaches the bundled CLI only through here. With no key, the CLI uses its own
        # login.
        env={} if key is None else {"ANTHROPIC_API_KEY": key.get_secret_value()},
    )
