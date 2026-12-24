"""Retrievers. Vector search for now; keyword and hybrid search are planned."""

from __future__ import annotations

from credit_agreement_rag import pipeline
from credit_agreement_rag.protocols import Embedder, VectorStore

from agentic_credit_rag.models import NO_FILTER, ScoredChunk, SearchFilter


class VectorRetriever:
    """Nearest chunks by embedding, using credit-agreement-rag's embedder and store.

    With no filter this is the baseline's own ``retrieve()``, so both systems start from the
    same ranking. The store can't filter, so a filtered search ranks the whole index and then
    drops chunks from other filings. That keeps "search only the Sixteenth Amendment" exact,
    and costs milliseconds at about 2,000 chunks.
    """

    def __init__(self, embedder: Embedder, store: VectorStore, *, index_size: int) -> None:
        self._embedder = embedder
        self._store = store
        self._index_size = index_size

    async def search(
        self, query: str, *, k: int, where: SearchFilter = NO_FILTER
    ) -> list[ScoredChunk]:
        limit = k if where.is_empty else self._index_size
        ranked = await pipeline.retrieve(query, embedder=self._embedder, store=self._store, k=limit)
        return [hit for hit in ranked if where.allows(hit.chunk)][:k]
