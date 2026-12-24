"""Every way a run can end, with a scripted model and the real tools."""

from __future__ import annotations

from typing import Any

import pytest
import structlog
from claude_agent_sdk import AssistantMessage, ProcessError, ResultError, TextBlock

from agentic_credit_rag.agent import ask
from tests.conftest import WiringFactory
from tests.fakes import SEARCH, FakeRunner, answers, calls, ends

Q = "What is the current Maturity Date?"
FIND = calls(SEARCH, query="Maturity Date shall mean", doc_ids=["a16"], k=2)


async def test_ok(wire: WiringFactory) -> None:
    runner = FakeRunner({Q: [FIND, answers("September 18, 2028.", "a16:00001")]})
    result = await ask(Q, wire(runner))
    assert result.status == "ok" and result.error is None
    assert result.answer is not None and result.answer.citations == ["a16:00001"]
    assert "a16:00001" in result.evidence_ids and len(result.evidence) == 2
    assert result.tool_calls == {SEARCH: 1}
    assert (result.num_turns, result.cost_usd, result.duration_ms) == (3, 0.02, 1500)
    assert (result.session_id, result.model_served) == ("session-1", "claude-opus-5-5")


async def test_a_citation_to_an_unread_chunk_is_dropped_and_counted(wire: WiringFactory) -> None:
    # base:00001 exists in the index, but this run never read it.
    runner = FakeRunner({Q: [FIND, answers("2028.", "a16:00001", "base:00001", "a16:00001")]})
    result = await ask(Q, wire(runner))
    assert result.answer is not None and result.answer.citations == ["a16:00001"]
    assert result.invalid_citations == 1


async def test_evidence_does_not_leak_between_questions(wire: WiringFactory) -> None:
    second = "And the margin?"
    runner = FakeRunner({Q: [FIND, answers("2028.")], second: [answers("7.00%.", "a16:00001")]})
    wiring = wire(runner)
    await ask(Q, wiring)
    result = await ask(second, wiring)
    assert result.evidence == [] and result.invalid_citations == 1


@pytest.mark.parametrize("subtype", ["error_max_turns", "error_max_budget_usd"])
async def test_limit(wire: WiringFactory, subtype: str) -> None:
    # The CLI reports the limit, and may then exit with an error. The report wins.
    script = [FIND, ends(subtype, errors=["limit reached"]), ResultError("exit 1")]
    result = await ask(Q, wire(FakeRunner({Q: script})))
    assert (result.status, result.subtype, result.error) == ("limit", subtype, "limit reached")
    assert result.answer is None and len(result.evidence) == 2 and result.cost_usd == 0.02


@pytest.mark.parametrize(
    ("script", "status", "error"),
    [
        ([ends()], "error", "no structured answer"),
        ([ends(structured_output={"answer": "2028"})], "error", "doesn't match the schema"),
        ([ends(is_error=True, result="API Error: 500")], "error", "API Error: 500"),
        ([ends("error_during_execution")], "error", "error_during_execution"),
        ([ends(is_error=True, stop_reason="refusal", result="flagged")], "refused", "flagged"),
        ([ProcessError("CLI crashed", exit_code=1)], "error", "CLI crashed"),
        ([], "error", "ended without a result"),
    ],
)
async def test_runs_without_an_answer(
    wire: WiringFactory, script: list[Any], status: str, error: str
) -> None:
    result = await ask(Q, wire(FakeRunner({Q: script})))
    assert result.status == status and result.answer is None
    assert result.error is not None and error in result.error


async def test_only_real_model_and_tool_names_are_reported(wire: WiringFactory) -> None:
    synthetic = AssistantMessage(content=[TextBlock(text="API Error")], model="<synthetic>")
    script = [FIND, calls("StructuredOutput", answer="x"), synthetic, answers("2028.")]
    result = await ask(Q, wire(FakeRunner({Q: script})))
    assert result.tool_calls == {SEARCH: 1}
    assert result.model_served == "claude-opus-5-5"


@pytest.mark.parametrize("logs_prompts", [False, True])
async def test_question_text_is_logged_only_on_request(
    wire: WiringFactory, logs_prompts: bool
) -> None:
    with structlog.testing.capture_logs() as logs:
        await ask(Q, wire(FakeRunner({Q: [answers("2028.")]}), logs_prompts=logs_prompts))
    [entry] = [e for e in logs if e["event"] == "question_finished"]
    assert (entry.get("question") == Q) is logs_prompts
