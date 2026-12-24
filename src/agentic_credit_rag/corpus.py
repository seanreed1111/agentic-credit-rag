"""Download the filings, build the index and load it again.

The work is credit-agreement-rag's: these functions pass it this repo's settings, and turn its
errors into messages that name ``acr`` commands.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx2
from credit_agreement_rag.chunking import FixedWindowChunker
from credit_agreement_rag.corpus import DEFAULT_LOCK, DEFAULT_MANIFEST, load_manifest
from credit_agreement_rag.download import (
    DownloadError,
    DownloadReport,
    HttpxFetcher,
    download_corpus,
)
from credit_agreement_rag.embedding import FastEmbedEmbedder
from credit_agreement_rag.models import ManifestEntry
from credit_agreement_rag.parsing import HtmlParser
from credit_agreement_rag.pipeline import CorpusError, IndexStats, build_index, index_meta
from credit_agreement_rag.protocols import Embedder
from credit_agreement_rag.store import IndexMismatchError, IndexNotFoundError, NumpyVectorStore

from agentic_credit_rag.catalog import IndexCatalog
from agentic_credit_rag.retrieval import VectorRetriever
from agentic_credit_rag.settings import Settings

USER_AGENT_HELP = (
    "ACR_EDGAR_USER_AGENT is not set. SEC asks every client to identify itself with contact "
    'details, for example in .env: ACR_EDGAR_USER_AGENT="agentic-credit-rag/0.1 Your Name '
    'you@example.com"'
)


class CorpusNotReadyError(RuntimeError):
    """The filings or the index are missing or out of date. The message says what to run."""


@dataclass(frozen=True)
class CorpusFiles:
    """The committed files that describe the corpus, relative to the repo root."""

    manifest: Path = DEFAULT_MANIFEST
    lock: Path = DEFAULT_LOCK

    def entries(self) -> list[ManifestEntry]:
        if not self.manifest.exists():
            raise CorpusNotReadyError(f"{self.manifest} not found; run acr from the repo root")
        return load_manifest(self.manifest)


@dataclass(frozen=True)
class LoadedIndex:
    retriever: VectorRetriever
    catalog: IndexCatalog


@contextmanager
def _naming_acr_commands() -> Generator[None]:
    try:
        yield
    except (CorpusError, IndexNotFoundError, IndexMismatchError) as exc:
        message = (
            str(exc)
            .replace("run scripts/download_edgar.py", "run `acr corpus fetch`")
            .replace("`cra index`", "`acr index`")
        )
        raise CorpusNotReadyError(message) from exc


def make_embedder(settings: Settings) -> FastEmbedEmbedder:
    return FastEmbedEmbedder(settings.embedding_model, cache_dir=settings.models_dir)


async def fetch_corpus(
    settings: Settings,
    client: httpx2.AsyncClient,
    *,
    files: CorpusFiles = CorpusFiles(),
    force: bool = False,
) -> DownloadReport:
    """Download every filing that doesn't already match the lock, and record its sha256."""
    if not settings.edgar_user_agent:
        raise CorpusNotReadyError(USER_AGENT_HELP)
    try:
        return await download_corpus(
            files.entries(),
            HttpxFetcher(client),
            raw_dir=settings.raw_dir,
            lock_path=files.lock,
            user_agent=settings.edgar_user_agent,
            force=force,
        )
    except DownloadError as exc:
        raise CorpusNotReadyError(f"download stopped at {exc.doc_id}: {exc.reason}") from exc


async def build_plain_index(
    settings: Settings,
    embedder: Embedder,
    *,
    files: CorpusFiles = CorpusFiles(),
) -> IndexStats:
    """Parse, chunk and embed every filing, exactly as the baseline does."""
    with _naming_acr_commands():
        return await build_index(
            files.entries(),
            parser=HtmlParser(),
            chunker=FixedWindowChunker(settings.chunk_words, settings.chunk_overlap_words),
            embedder=embedder,
            store=NumpyVectorStore(),
            raw_dir=settings.raw_dir,
            index_dir=settings.index_dir,
            lock_path=files.lock,
            chunk_words=settings.chunk_words,
            chunk_overlap_words=settings.chunk_overlap_words,
        )


async def load_index(
    settings: Settings,
    embedder: Embedder,
    *,
    files: CorpusFiles = CorpusFiles(),
) -> LoadedIndex:
    """The saved index, or an error if it is missing or was built with other settings."""
    store = NumpyVectorStore()
    with _naming_acr_commands():
        meta = index_meta(embedder, settings.chunk_words, settings.chunk_overlap_words, files.lock)
        await store.load(settings.index_dir, meta)
    catalog = IndexCatalog.load(files.entries(), settings.index_dir)
    return LoadedIndex(
        retriever=VectorRetriever(embedder, store, index_size=len(store)), catalog=catalog
    )
