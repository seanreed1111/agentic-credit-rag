"""Fetching, indexing and loading, with a mock transport and a hashing embedder."""

from __future__ import annotations

from pathlib import Path

import httpx2
import pytest
from credit_agreement_rag.corpus import load_lock
from credit_agreement_rag.embedding import HashEmbedder

from agentic_credit_rag.corpus import (
    CorpusFiles,
    CorpusNotReadyError,
    build_plain_index,
    fetch_corpus,
    load_index,
    make_embedder,
)
from tests.conftest import FIXTURES, FixtureCorpus
from tests.fakes import make_settings

AGENT = "agentic-credit-rag-tests/0.1 Test Person test@example.com"


def _edgar(requests: list[httpx2.Request]) -> httpx2.AsyncClient:
    """An EDGAR that serves the fixture filings, padded past the 10 KB minimum."""

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        body = (FIXTURES / request.url.path.rsplit("/", 1)[-1]).read_bytes()
        padding = b"<!-- " + b"x" * 10_240 + b" -->"
        return httpx2.Response(200, headers={"content-type": "text/html"}, content=body + padding)

    return httpx2.AsyncClient(transport=httpx2.MockTransport(handle))


async def test_fetch_identifies_itself_and_locks_every_file(tmp_path: Path) -> None:
    settings = make_settings(data_dir=tmp_path / "data", edgar_user_agent=AGENT)
    files = CorpusFiles(manifest=FIXTURES / "documents.toml", lock=tmp_path / "lock.json")
    requests: list[httpx2.Request] = []
    async with _edgar(requests) as client:
        report = await fetch_corpus(settings, client, files=files)
        again = await fetch_corpus(settings, client, files=files)
    assert report.fetched == ["a16", "base", "a10"]
    assert again.skipped == ["a16", "base", "a10"] and len(requests) == 3
    assert {r.headers["user-agent"] for r in requests} == {AGENT}
    assert set(load_lock(files.lock).documents) == {"a16", "base", "a10"}
    assert (settings.raw_dir / "a16.htm").exists()


async def test_fetch_needs_a_user_agent(tmp_path: Path) -> None:
    requests: list[httpx2.Request] = []
    async with _edgar(requests) as client:
        with pytest.raises(CorpusNotReadyError, match="ACR_EDGAR_USER_AGENT"):
            await fetch_corpus(make_settings(data_dir=tmp_path), client)
    assert requests == []


async def test_fetch_names_the_filing_it_stopped_at(tmp_path: Path) -> None:
    settings = make_settings(data_dir=tmp_path / "data", edgar_user_agent=AGENT)
    files = CorpusFiles(manifest=FIXTURES / "documents.toml", lock=tmp_path / "lock.json")
    transport = httpx2.MockTransport(lambda request: httpx2.Response(403))
    async with httpx2.AsyncClient(transport=transport) as client:
        with pytest.raises(CorpusNotReadyError, match="stopped at a16: HTTP 403"):
            await fetch_corpus(settings, client, files=files)


async def test_index_then_load(corpus: FixtureCorpus) -> None:
    stats = await build_plain_index(corpus.settings, HashEmbedder(), files=corpus.files)
    assert {d.doc_id for d in stats.docs} == {"a16", "base", "a10"}
    loaded = await load_index(corpus.settings, HashEmbedder(), files=corpus.files)
    assert len(loaded.catalog) == stats.total_chunks > 9
    assert (corpus.settings.data_dir / "index" / "plain" / "vectors.npy").exists()


async def test_errors_name_acr_commands(corpus: FixtureCorpus) -> None:
    with pytest.raises(CorpusNotReadyError, match=r"run `acr index` first"):
        await load_index(corpus.settings, HashEmbedder(), files=corpus.files)

    await build_plain_index(corpus.settings, HashEmbedder(), files=corpus.files)
    changed = corpus.settings.model_copy(update={"chunk_words": 50})
    with pytest.raises(CorpusNotReadyError, match=r"re-run `acr index`[\s\S]*chunk_words"):
        await load_index(changed, HashEmbedder(), files=corpus.files)

    (corpus.settings.raw_dir / "a10.htm").unlink()
    with pytest.raises(CorpusNotReadyError, match=r"a10: .*run `acr corpus fetch`"):
        await build_plain_index(corpus.settings, HashEmbedder(), files=corpus.files)

    corpus.files.lock.unlink()
    with pytest.raises(CorpusNotReadyError, match=r"run `acr corpus fetch`"):
        await load_index(corpus.settings, HashEmbedder(), files=corpus.files)


def test_wrong_folder_is_explained(tmp_path: Path) -> None:
    with pytest.raises(CorpusNotReadyError, match="repo root"):
        CorpusFiles(manifest=tmp_path / "missing.toml").entries()


def test_real_embedder_is_the_baselines_model() -> None:
    embedder = make_embedder(make_settings())  # built lazily: nothing is downloaded here
    assert (embedder.model_name, embedder.dim) == ("nomic-ai/nomic-embed-text-v1.5", 768)
