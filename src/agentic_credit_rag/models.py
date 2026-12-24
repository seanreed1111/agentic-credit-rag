"""Data shapes shared across the package.

Chunks, scored chunks and the ``Answer`` schema come from credit-agreement-rag, so its judge
and evaluators can score this agent's answers unchanged.
"""

from __future__ import annotations

from datetime import date

from credit_agreement_rag.models import Answer, Chunk, ScoredChunk
from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "NO_FILTER",
    "Answer",
    "Chunk",
    "DocumentInfo",
    "ScoredChunk",
    "SearchChunksInput",
    "SearchFilter",
]


class DocumentInfo(BaseModel):
    """One filing in the corpus."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    title: str
    doc_date: date
    has_conformed_copy: bool


class SearchFilter(BaseModel):
    """Which filings a search may return chunks from. Both dates are inclusive."""

    model_config = ConfigDict(frozen=True)

    doc_ids: frozenset[str] | None = None
    after: date | None = None
    before: date | None = None

    @property
    def is_empty(self) -> bool:
        return self.doc_ids is None and self.after is None and self.before is None

    def allows(self, chunk: Chunk) -> bool:
        return (
            (self.doc_ids is None or chunk.doc_id in self.doc_ids)
            and (self.after is None or chunk.doc_date >= self.after)
            and (self.before is None or chunk.doc_date <= self.before)
        )


NO_FILTER = SearchFilter()


class SearchChunksInput(BaseModel):
    """Input of the ``search_chunks`` tool. The field descriptions are what the agent reads."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        description="What to look for, in the words the agreement would use. Search one thing "
        "at a time.",
    )
    k: int | None = Field(
        default=None, ge=1, le=20, description="How many chunks to return. Omit for the default."
    )
    doc_ids: list[str] | None = Field(
        default=None,
        description="Search only these filings. A filing's id is the part of a chunk id before "
        'the colon, e.g. "a16" for the Sixteenth Amendment or "base" for the original agreement.',
    )
    after: date | None = Field(
        default=None, description="Search only filings dated on or after this day (YYYY-MM-DD)."
    )
    before: date | None = Field(
        default=None, description="Search only filings dated on or before this day (YYYY-MM-DD)."
    )
