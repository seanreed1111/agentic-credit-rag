"""What the agent read while answering one question.

Tools write to the ``EvidenceLog`` as they return chunks, so the log is a fact about this
process and not something the model claims. An answer may only cite chunks that are in it.
"""

from __future__ import annotations

from collections.abc import Iterable

from agentic_credit_rag.models import ScoredChunk, ToolCallTrace


class EvidenceLog:
    """Chunks returned to the agent and the tool calls it made. One log per question."""

    def __init__(self) -> None:
        self._hits: dict[str, ScoredChunk] = {}
        self.tool_calls: list[ToolCallTrace] = []

    def add(self, hits: Iterable[ScoredChunk]) -> None:
        """Record chunks in the order first read. A chunk read twice keeps its first score."""
        for hit in hits:
            self._hits.setdefault(hit.chunk.chunk_id, hit)

    def hits(self) -> list[ScoredChunk]:
        return list(self._hits.values())

    def ids(self) -> list[str]:
        return list(self._hits)

    def __contains__(self, chunk_id: object) -> bool:
        return chunk_id in self._hits

    def __len__(self) -> int:
        return len(self._hits)
