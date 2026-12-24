"""The swappable parts. Code depends on these protocols, never on a concrete class.

``ApiKeyProvider`` lives in ``keys.py``. credit-agreement-rag's own protocols (``Parser``,
``Chunker``, ``Embedder``, ``VectorStore``, ``Judge``) are used as they are.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Protocol

from claude_agent_sdk import ClaudeAgentOptions, Message

from agentic_credit_rag.models import NO_FILTER, Chunk, DocumentInfo, ScoredChunk, SearchFilter


class Retriever(Protocol):
    """Finds the chunks that best match a query, best first."""

    async def search(
        self, query: str, *, k: int, where: SearchFilter = NO_FILTER
    ) -> list[ScoredChunk]: ...


class DocumentCatalog(Protocol):
    """What is in the corpus: its filings and their chunks."""

    def documents(self) -> Sequence[DocumentInfo]:
        """Every filing, oldest first."""
        ...

    def chunk(self, chunk_id: str) -> Chunk | None: ...

    def neighbors(self, chunk_id: str, n: int) -> list[Chunk]:
        """The chunk and up to ``n`` chunks on each side, in the same filing and in order."""
        ...


class AgentSession(Protocol):
    """One conversation with the agent."""

    def send(self, prompt: str) -> AsyncIterator[Message]:
        """Send a user turn and stream messages up to that turn's ``ResultMessage``."""
        ...


class AgentRunner(Protocol):
    """Opens agent sessions. Tests use a fake that yields scripted messages."""

    def session(self, options: ClaudeAgentOptions) -> AbstractAsyncContextManager[AgentSession]: ...
