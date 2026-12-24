"""A small index built from the fixture filings with a hashing embedder: no model, no network."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from credit_agreement_rag.corpus import LockEntry, ManifestLock, save_lock, sha256_bytes
from credit_agreement_rag.embedding import HashEmbedder

from agentic_credit_rag.corpus import CorpusFiles, LoadedIndex, build_plain_index, load_index
from agentic_credit_rag.keys import StaticKeyProvider
from agentic_credit_rag.protocols import AgentRunner, Retriever
from agentic_credit_rag.settings import Settings
from agentic_credit_rag.wiring import Wiring
from tests.fakes import FAKE_KEY, make_settings

FIXTURES = Path(__file__).parent / "fixtures"


@dataclass(frozen=True)
class FixtureCorpus:
    settings: Settings
    files: CorpusFiles


@pytest.fixture
def corpus(tmp_path: Path) -> FixtureCorpus:
    """The fixture filings, "downloaded" and locked, with no index yet."""
    settings = make_settings(data_dir=tmp_path / "data", chunk_words=60, chunk_overlap_words=10)
    files = CorpusFiles(
        manifest=FIXTURES / "documents.toml", lock=tmp_path / "corpus" / "manifest.lock.json"
    )
    settings.raw_dir.mkdir(parents=True)
    lock = ManifestLock()
    for entry in files.entries():
        body = (FIXTURES / entry.filename).read_bytes()
        (settings.raw_dir / f"{entry.id}.htm").write_bytes(body)
        lock.documents[entry.id] = LockEntry(
            filename=entry.filename,
            url=entry.url,
            sha256=sha256_bytes(body),
            bytes=len(body),
            fetched_at="2026-12-24T00:00:00+00:00",
        )
    save_lock(lock, files.lock)
    return FixtureCorpus(settings, files)


@pytest.fixture
async def index(corpus: FixtureCorpus) -> LoadedIndex:
    await build_plain_index(corpus.settings, HashEmbedder(), files=corpus.files)
    return await load_index(corpus.settings, HashEmbedder(), files=corpus.files)


WiringFactory = Callable[..., Wiring]


@pytest.fixture
def wire(corpus: FixtureCorpus, index: LoadedIndex) -> WiringFactory:
    """wire(runner, **settings) puts a runner on the fixture index."""

    def make(
        runner: AgentRunner, *, retriever: Retriever | None = None, **overrides: Any
    ) -> Wiring:
        return Wiring(
            settings=corpus.settings.model_copy(update=overrides),
            retriever=retriever or index.retriever,
            catalog=index.catalog,
            runner=runner,
            key_provider=StaticKeyProvider(FAKE_KEY),
        )

    return make
