"""The full eval on four questions: scripted agent, real tools, credit-agreement-rag's fakes."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from credit_agreement_rag.evaluation import EvalRun, ResultRow
from credit_agreement_rag.judging import FakeJudge
from credit_agreement_rag.models import Verdict

from agentic_credit_rag.evaluation import (
    AgentEvalRun,
    load_baseline,
    run_agent_eval,
    summary_markdown,
    write_agent_results,
)
from tests.conftest import WiringFactory
from tests.fakes import SEARCH, FakeRunner, answers, calls, ends, make_question

MATURITY = make_question(
    "Q01",
    "What is the Maturity Date?",
    quote="with respect to all Loans, September 18, 2028",
    answer="September 18, 2028.",
    answer_type="changed",
)
FISCAL = make_question(
    "Q02",
    "When does the fiscal year end?",
    quote="Change its fiscal year from March 31",
    answer="March 31.",
)
RATIO = make_question(
    "Q03",
    "Is there a coverage ratio?",
    quote="",
    answer="The documents don't contain it.",
    answer_type="not_in_docs",
)
LIMIT = make_question("Q04", "Compare every margin.", quote="7.00% per annum", answer="7.00%.")

SCRIPTS = {
    MATURITY.question: [
        calls(SEARCH, query="Maturity Date shall mean", doc_ids=["a16"], k=2),
        answers("It is September 18, 2028.", "a16:00001"),
    ],
    FISCAL.question: [calls(SEARCH, query="fiscal year", k=20), answers("June 30.", "zz:00000")],
    RATIO.question: [
        calls(SEARCH, query="coverage ratio", k=1),
        answers("The documents don't contain a coverage ratio.", not_in_documents=True),
    ],
    LIMIT.question: [ends("error_max_budget_usd", errors=["Reached maximum budget"])],
}
STARTED = datetime(2026, 12, 24, 17, 31, tzinfo=UTC)


@pytest.fixture
async def eval_run(wire: WiringFactory) -> AgentEvalRun:
    wiring = wire(FakeRunner(SCRIPTS), edgar_user_agent="acr/0.1 Test Person test@example.com")
    return await run_agent_eval(
        [MATURITY, FISCAL, RATIO, LIMIT],
        wiring=wiring,
        judge=FakeJudge(),
        progress=False,
        now=lambda: STARTED,
        git_sha=lambda: "abc1234",
    )


async def test_scores(eval_run: AgentEvalRun) -> None:
    rows = {r.id: r for r in eval_run.rows}
    right, wrong, abstained, limited = (rows[q].scores for q in ("Q01", "Q02", "Q03", "Q04"))

    assert right["correctness"] == 1.0
    assert right["retrieval_hit"] == right["citation_quote_hit"] == 1.0
    assert (right["evidence_chunks"], right["tool_calls"], right["cost_usd"]) == (2.0, 1.0, 0.02)

    # The agent read the right passage, answered wrongly and cited a chunk it never read.
    assert (wrong["correctness"], wrong["retrieval_hit"], wrong["citation_doc_hit"]) == (0, 1, 0)
    assert rows["Q02"].invalid_citations == 1

    assert abstained["abstained_correctly"] == abstained["correctness"] == 1.0

    # A run that hit a limit scores 0 and says so.
    assert (limited["correctness"], limited["budget_or_turn_limit_hit"]) == (0.0, 1.0)
    assert rows["Q04"].agent_status == "limit" and rows["Q04"].answer is None
    assert eval_run.agent_cost_usd == pytest.approx(0.08)


async def test_results_files_hold_no_personal_details(
    eval_run: AgentEvalRun, tmp_path: Path
) -> None:
    json_path, md_path = write_agent_results(eval_run, tmp_path)
    assert json_path.name == "20261224T173100Z-abc1234.json"
    text = json_path.read_text() + md_path.read_text()
    assert "FAKEFAKEFAKE" not in text and "test@example.com" not in text
    payload = json.loads(json_path.read_text())
    assert payload["totals"]["accuracy"] == 0.5
    assert payload["settings"]["max_budget_usd"] == 0.5


async def test_summary_without_and_with_a_baseline(eval_run: AgentEvalRun, tmp_path: Path) -> None:
    alone = summary_markdown(eval_run)
    assert "2026-12-24 12:31 PM EST" in alone
    assert "Baseline: not available yet" in alone
    assert "| changed | 1 | 100% | n/a |" in alone
    assert "(scored 0): Q04" in alone

    path = tmp_path / "baseline.json"
    assert load_baseline(path) is None
    # A question the agent wasn't asked (Q99) must not count in the baseline's column.
    path.write_text(_baseline({"Q01": 0.0, "Q02": 1.0, "Q99": 0.0}).model_dump_json())
    compared = summary_markdown(eval_run, load_baseline(path))
    assert "| changed | 1 | 100% | 0% |" in compared
    assert "| static | 2 | 0% | 100% |" in compared
    assert "| all | 4 | 50% | 50% |" in compared


async def test_a_judge_failure_is_reported_and_not_scored(wire: WiringFactory) -> None:
    class BrokenJudge:
        async def grade(self, question: str, gold_answer: str, system_answer: str) -> Verdict:
            raise RuntimeError("judge stopped")

    run = await run_agent_eval(
        [MATURITY], wiring=wire(FakeRunner(SCRIPTS)), judge=BrokenJudge(), progress=False
    )
    assert "correctness" not in run.rows[0].scores
    assert "the judge failed: Q01" in summary_markdown(run)


def _baseline(correctness: dict[str, float]) -> EvalRun:
    types = {"Q01": "changed"}
    return EvalRun(
        started_at_utc=STARTED,
        git_sha="def5678",
        settings={},
        rows=[
            ResultRow(
                id=qid,
                run=1,
                question="",
                difficulty="EASY",
                answer_type=types.get(qid, "static"),
                gold_answer="",
                answer="",
                not_in_documents=False,
                citations=[],
                status="ok",
                model_served=None,
                retrieved_ids=[],
                scores={"correctness": score},
                judge_reason=None,
                input_tokens=0,
                output_tokens=0,
                latency_s=0,
                invalid_citations=0,
                error=None,
            )
            for qid, score in correctness.items()
        ],
        judge_input_tokens=0,
        judge_output_tokens=0,
        price_input_per_mtok=4,
        price_output_per_mtok=20,
    )
