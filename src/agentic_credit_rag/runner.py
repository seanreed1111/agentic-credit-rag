"""``AgentRunner`` backed by the Claude Agent SDK."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager

from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, Message

from agentic_credit_rag.protocols import AgentSession


class SdkSession:
    """One conversation: a ``ClaudeSDKClient`` and the CLI subprocess behind it."""

    def __init__(self, client: ClaudeSDKClient) -> None:
        self._client = client

    async def send(self, prompt: str) -> AsyncIterator[Message]:
        await self._client.query(prompt)
        async for message in self._client.receive_response():
            yield message


class SdkRunner:
    """Starts one CLI subprocess per session and stops it when the session closes."""

    @asynccontextmanager
    async def session(self, options: ClaudeAgentOptions) -> AsyncGenerator[AgentSession]:
        async with ClaudeSDKClient(options=options) as client:
            yield SdkSession(client)
