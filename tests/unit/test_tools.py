"""The in-process ``credit`` server, called through a real MCP client."""

from __future__ import annotations

from typing import Any

import pytest
from mcp import Client

from agentic_credit_rag.corpus import LoadedIndex
from agentic_credit_rag.evidence import EvidenceLog
from agentic_credit_rag.models import ScoredChunk, SearchChunksInput
from agentic_credit_rag.tools import ALL_TOOLS, SERVER_NAME, make_credit_server


def _server(index: LoadedIndex, evidence: EvidenceLog) -> Any:
    config = make_credit_server(index.retriever, index.catalog, evidence, default_k=2)
    return config["instance"]


def _text(result: Any) -> str:
    return "".join(block.text for block in result.content)


async def test_the_agent_sees_the_real_schema(index: LoadedIndex) -> None:
    async with Client(_server(index, EvidenceLog())) as client:
        tools = (await client.list_tools()).tools
    assert [f"mcp__{SERVER_NAME}__{t.name}" for t in tools] == list(ALL_TOOLS)
    [search] = tools
    assert search.input_schema == SearchChunksInput.model_json_schema()
    assert set(search.input_schema["properties"]) == {"query", "k", "doc_ids", "after", "before"}
    assert search.annotations is not None and search.annotations.read_only_hint is True
    assert (search.meta or {})["anthropic/maxResultSizeChars"] == 500_000


async def test_returned_chunks_become_evidence(index: LoadedIndex) -> None:
    evidence = EvidenceLog()
    async with Client(_server(index, evidence)) as client:
        first = await client.call_tool("search_chunks", {"query": "Maturity Date"})
        await client.call_tool("search_chunks", {"query": "Applicable Margin", "k": 3})
    assert not first.is_error
    assert _text(first).count("<chunk id=") == 2  # the default k
    assert 2 <= len(evidence) <= 5
    assert all(f'id="{chunk_id}"' in _text(first) for chunk_id in evidence.ids()[:2])


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"query": "x", "doc_ids": ["a99"]}, "unknown doc_ids: a99. Use any of: base, a10, a16"),
        ({"query": "x", "after": "last year"}, "after: Input should be a valid date"),
        ({"query": "x", "k": 50}, "50 is greater than the maximum of 20"),
        ({}, "'query' is a required property"),
    ],
)
async def test_bad_input_is_an_error_the_agent_can_read(
    index: LoadedIndex, args: dict[str, Any], message: str
) -> None:
    evidence = EvidenceLog()
    async with Client(_server(index, evidence)) as client:
        result = await client.call_tool("search_chunks", args)
    assert result.is_error and message in _text(result)
    assert len(evidence) == 0


async def test_evidence_keeps_the_first_score(index: LoadedIndex) -> None:
    [hit] = await index.retriever.search("Maturity Date", k=1)
    evidence = EvidenceLog()
    evidence.add([hit])
    evidence.add([ScoredChunk(chunk=hit.chunk, score=0.0)])
    assert evidence.hits() == [hit]
    assert hit.chunk.chunk_id in evidence and "zz:00000" not in evidence
