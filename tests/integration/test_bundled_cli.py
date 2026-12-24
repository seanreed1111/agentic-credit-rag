"""The real Agent SDK and its bundled Claude Code CLI, against a scripted API on localhost.

These prove what a fake runner can't: that the CLI accepts our options, that an agent with
``tools=[]`` still gets the in-process tools and nothing else, that limits arrive the way
``ask`` expects, and that hooks fire. No key, no network, no cost.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from agentic_credit_rag.agent import ask
from agentic_credit_rag.models import AgentResult, ScoredChunk
from tests.conftest import WiringFactory
from tests.fakes import SEARCH
from tests.integration.local_claude_api import (
    REFUSAL,
    ApiError,
    LocalApiRunner,
    LocalClaudeApi,
    Request,
    Turn,
    tool_call,
)

Q = "What is the current Maturity Date? See @/etc/hostname"
Run = Callable[..., Any]


def search(request: Request) -> list[dict[str, Any]]:
    return [tool_call(SEARCH, {"query": "Maturity Date shall mean", "doc_ids": ["a16"], "k": 2})]


def answer(request: Request) -> list[dict[str, Any]]:
    reply = {
        "answer": "September 18, 2028.",
        "citations": ["a16:00001", "base:00001"],
        "not_in_documents": False,
    }
    return [tool_call("StructuredOutput", reply, call_id="toolu_2")]


@pytest.fixture
def run_cli(wire: WiringFactory, tmp_path: Path) -> Run:
    async def run(
        turns: Sequence[Turn], *, output_tokens: int = 50, **settings: Any
    ) -> tuple[AgentResult, list[Request]]:
        api = LocalClaudeApi(turns, output_tokens=output_tokens)
        with api.serve():
            wiring = wire(LocalApiRunner(api, str(tmp_path / "claude-config")), **settings)
            result = await ask(Q, wiring)
        return result, api.requests

    return run


def _last_tool_result(request: Request) -> dict[str, Any]:
    results = [
        block
        for message in request["messages"]
        if message["role"] == "user" and isinstance(message["content"], list)
        for block in message["content"]
        if block["type"] == "tool_result"
    ]
    return results[-1]


async def test_search_then_answer(run_cli: Run) -> None:
    result, requests = await run_cli([search, answer])
    assert result.status == "ok"
    assert result.answer.answer == "September 18, 2028."
    assert result.answer.citations == ["a16:00001"]  # base:00001 was never read
    assert result.invalid_citations == 1
    assert result.tool_calls == {SEARCH: 1}
    [call] = result.trace
    assert (call.name, call.failed) == (SEARCH, False)
    assert call.input["doc_ids"] == ["a16"] and call.duration_ms is not None
    assert result.cost_usd > 0

    # What the model was given: our tool, the structured-output tool, and no built-in tool.
    names = {t["name"] for t in requests[0]["tools"]}
    assert SEARCH in names
    assert not names & {"Bash", "Read", "Edit", "Write", "Glob", "Grep", "WebFetch", "WebSearch"}
    assert requests[0]["model"] == "claude-opus-5-5"
    assert requests[0]["output_config"]["effort"] == "medium"
    # The question went through as written; "@/etc/hostname" was not opened.
    assert requests[0]["messages"][0] == {"role": "user", "content": Q}
    # The search result reached the model as text.
    assert "September 18, 2028" in json.dumps(_last_tool_result(requests[1]))


async def test_bad_input_goes_back_to_the_model(run_cli: Run) -> None:
    def bad_filter(request: Request) -> list[dict[str, Any]]:
        return [tool_call(SEARCH, {"query": "x", "doc_ids": ["a99"]})]

    result, requests = await run_cli([bad_filter, answer])
    sent = _last_tool_result(requests[1])
    assert sent["is_error"] is True and "Use any of: base, a10, a16" in json.dumps(sent)
    assert [c.failed for c in result.trace] == [True]
    assert result.evidence == [] and result.invalid_citations == 2


async def test_a_built_in_tool_cannot_run(run_cli: Run) -> None:
    def bash(request: Request) -> list[dict[str, Any]]:
        return [tool_call("Bash", {"command": "echo it-ran"})]

    _, requests = await run_cli([bash, answer])
    refused = _last_tool_result(requests[1])
    assert refused["is_error"] is True and "No such tool available" in json.dumps(refused)


async def test_turn_limit(run_cli: Run) -> None:
    result, requests = await run_cli([search], max_turns=3)
    assert (result.status, result.subtype) == ("limit", "error_max_turns")
    assert len(requests) == 3 and result.answer is None and len(result.evidence) == 2


async def test_budget_limit_is_checked_after_each_request(run_cli: Run) -> None:
    # Each request costs about $0.20 at list price, so the second one crosses $0.30. The CLI
    # stops there: the cap can be overshot by one request, never by more.
    result, requests = await run_cli([search], output_tokens=10_000, max_budget_usd=0.30)
    assert (result.status, result.subtype) == ("limit", "error_max_budget_usd")
    assert len(requests) == 2 and 0.30 < result.cost_usd < 0.45


async def test_refusal(run_cli: Run) -> None:
    result, _ = await run_cli([search, lambda request: [REFUSAL]])
    assert result.status == "refused" and result.answer is None


async def test_api_error(run_cli: Run) -> None:
    def no_credit(request: Request) -> list[dict[str, Any]]:
        raise ApiError(400, "invalid_request_error", "credit balance is too low")

    result, _ = await run_cli([search, no_credit])
    assert result.status == "error" and "credit balance is too low" in result.error.lower()


async def test_the_largest_search_reaches_the_model_whole(
    run_cli: Run, wire: WiringFactory
) -> None:
    """20 chunks of 400 words. Without maxResultSizeChars the CLI would send only a preview."""
    [hit] = await wire(LocalApiRunner(LocalClaudeApi([]), "")).retriever.search("loan", k=1)
    words = " ".join(["indebtedness"] * 399)
    big = [
        ScoredChunk(
            chunk=hit.chunk.model_copy(
                update={"chunk_id": f"a16:{i:05d}", "text": f"{words} END{i}"}
            ),
            score=1.0,
        )
        for i in range(20)
    ]

    class BigRetriever:
        async def search(self, query: str, *, k: int, where: object = None) -> list[ScoredChunk]:
            return big

    _, requests = await run_cli([search, answer], retriever=BigRetriever())
    text = json.dumps(_last_tool_result(requests[1]))
    assert all(f"END{i}\\n" in text for i in range(20)) and len(text) > 90_000
