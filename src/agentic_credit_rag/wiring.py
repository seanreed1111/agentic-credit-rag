"""Builds everything the agent needs, once. The CLI, the eval and the tests share it."""

from __future__ import annotations

from dataclasses import dataclass

from credit_agreement_rag.protocols import Embedder

from agentic_credit_rag.corpus import CorpusFiles, load_index, make_embedder
from agentic_credit_rag.keys import ApiKeyProvider, SettingsKeyProvider
from agentic_credit_rag.protocols import AgentRunner, DocumentCatalog, Retriever
from agentic_credit_rag.runner import SdkRunner
from agentic_credit_rag.settings import Settings


@dataclass(frozen=True)
class Wiring:
    settings: Settings
    retriever: Retriever
    catalog: DocumentCatalog
    runner: AgentRunner
    key_provider: ApiKeyProvider


async def build_wiring(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    runner: AgentRunner | None = None,
    files: CorpusFiles | None = None,
) -> Wiring:
    """Load the index and put the parts together. Pass a part to replace it."""
    index = await load_index(
        settings, embedder or make_embedder(settings), files=files or CorpusFiles()
    )
    return Wiring(
        settings=settings,
        retriever=index.retriever,
        catalog=index.catalog,
        runner=runner or SdkRunner(),
        key_provider=SettingsKeyProvider(settings),
    )
