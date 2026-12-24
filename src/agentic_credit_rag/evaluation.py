"""The full eval: the agent answers every question, then the baseline's own scorers grade it.

Answers go through credit-agreement-rag's judge and evaluators unchanged, so its results and
these can sit side by side. One new evaluator adds what only an agent has: turns, tool calls,
chunks read, cost, and whether the run hit a limit.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from credit_agreement_rag.evalset import EvalQuestion
from credit_agreement_rag.evaluation import (
    Correctness,
    EvalRun,
    ResultRow,
    RetrievalAndCitations,
    TaskOutput,
    eastern_label,
    git_short_sha,
)
from credit_agreement_rag.models import AnswerResult
from credit_agreement_rag.protocols import Judge
from pydantic import BaseModel, Field
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext

from agentic_credit_rag.agent import ask
from agentic_credit_rag.models import AgentResult
from agentic_credit_rag.wiring import Wiring

ANSWER_TYPES = ("static", "changed", "not_in_docs")
DIFFICULTIES = ("EASY", "MEDIUM", "HARD")

# Settings written into a results file, by name. Results files are committed, so this is a list
# of what may appear: never the API key, and never the EDGAR contact details.
REPORTED_SETTINGS = {
    "embedding_model",
    "chunk_words",
    "chunk_overlap_words",
    "top_k",
    "model",
    "effort",
    "max_turns",
    "max_budget_usd",
    "judge_model",
    "judge_effort",
}


class AgentTaskOutput(TaskOutput):
    """The baseline's ``TaskOutput`` plus the agent's own result.

    ``hits`` is every chunk the agent read. That is often more than the baseline's 8, so
    ``retrieval_hit`` is an upper bound next to the baseline's; reports show the count beside it.
    """

    agent: AgentResult


def to_task_output(result: AgentResult) -> AgentTaskOutput:
    """Map an agent result to the shape the baseline's evaluators read."""
    return AgentTaskOutput(
        result=AnswerResult(
            answer=result.answer,
            # The baseline has no "limit" status. No answer scores 0 either way.
            status="error" if result.status == "limit" else result.status,
            model_served=result.model_served,
            latency_s=result.duration_ms / 1000,
            retrieved_ids=result.evidence_ids,
            invalid_citations=result.invalid_citations,
            error=result.error,
        ),
        hits=result.evidence,
        agent=result,
    )


@dataclass
class AgentBehaviour(Evaluator[EvalQuestion, AgentTaskOutput, None]):
    """What the agent did to get its answer. Counted, not judged."""

    def evaluate(self, ctx: EvaluatorContext[EvalQuestion, AgentTaskOutput, None]) -> Any:
        agent = ctx.output.agent
        return {
            "turns": float(agent.num_turns),
            "tool_calls": float(sum(agent.tool_calls.values())),
            "evidence_chunks": float(len(agent.evidence)),
            "cost_usd": agent.cost_usd,
            "budget_or_turn_limit_hit": float(agent.status == "limit"),
        }


class AgentResultRow(ResultRow):
    """The baseline's row plus the agent's own status, tool calls and trace."""

    agent_status: str
    agent_subtype: str | None
    tool_calls: dict[str, int]
    trace: list[dict[str, Any]]


class AgentEvalRun(BaseModel):
    started_at_utc: datetime
    git_sha: str
    settings: dict[str, Any]
    rows: list[AgentResultRow]
    judge_cost_usd: float = Field(description="Judge tokens at the list prices in Settings.")

    @property
    def agent_cost_usd(self) -> float:
        return sum(r.scores.get("cost_usd", 0.0) for r in self.rows)


async def run_agent_eval(
    questions: Sequence[EvalQuestion],
    *,
    wiring: Wiring,
    judge: Judge,
    progress: bool = True,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    git_sha: Callable[[], str] = git_short_sha,
) -> AgentEvalRun:
    settings = wiring.settings
    started = now()

    async def task(q: EvalQuestion) -> AgentTaskOutput:
        return to_task_output(await ask(q.question, wiring))

    dataset = Dataset[EvalQuestion, AgentTaskOutput, None](
        name="quantum-term-loan-agent",
        cases=[Case(name=q.id, inputs=q) for q in questions],
        evaluators=[Correctness(judge), RetrievalAndCitations(), AgentBehaviour()],
    )
    report = await dataset.evaluate(
        task, max_concurrency=settings.eval_max_concurrency, progress=progress
    )
    if report.failures:
        # ask() turns every run that fails into a result, so this is a bug, not a bad answer.
        details = "; ".join(f"{f.name}: {f.error_message}" for f in report.failures)
        raise RuntimeError(f"the eval task crashed for {details}")
    rows = [
        _row(case.inputs, case.output, case.scores, case.evaluator_failures)
        for case in report.cases
    ]
    return AgentEvalRun(
        started_at_utc=started,
        git_sha=git_sha(),
        settings=settings.model_dump(mode="json", include=REPORTED_SETTINGS),
        rows=sorted(rows, key=lambda r: r.id),
        judge_cost_usd=(
            getattr(judge, "input_tokens", 0) * settings.price_input_per_mtok
            + getattr(judge, "output_tokens", 0) * settings.price_output_per_mtok
        )
        / 1_000_000,
    )


def _row(
    q: EvalQuestion, out: AgentTaskOutput, scores: dict[str, Any], evaluator_failures: Sequence[Any]
) -> AgentResultRow:
    answer = out.result.answer
    return AgentResultRow(
        id=q.id,
        run=1,
        question=q.question,
        difficulty=q.difficulty,
        answer_type=q.answer_type,
        gold_answer=q.answer,
        answer=answer.answer if answer else None,
        not_in_documents=answer.not_in_documents if answer else None,
        citations=answer.citations if answer else [],
        status=out.result.status,
        model_served=out.result.model_served,
        retrieved_ids=out.result.retrieved_ids,
        scores={name: float(s.value) for name, s in scores.items()},
        judge_reason=scores["correctness"].reason if "correctness" in scores else None,
        input_tokens=0,  # the SDK reports cost, which already covers caching; see cost_usd
        output_tokens=0,
        latency_s=out.result.latency_s,
        invalid_citations=out.result.invalid_citations,
        error=out.result.error,
        evaluator_failures=[f"{f.name}: {f.error_message}" for f in evaluator_failures],
        agent_status=out.agent.status,
        agent_subtype=out.agent.subtype,
        tool_calls=out.agent.tool_calls,
        trace=[t.model_dump(mode="json") for t in out.agent.trace],
    )


# --- reporting ----------------------------------------------------------------------------


def _mean(rows: Sequence[ResultRow], score: str) -> float | None:
    values = [r.scores[score] for r in rows if score in r.scores]
    return sum(values) / len(values) if values else None


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _num(value: float | None, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def _table(
    run: AgentEvalRun, baseline: EvalRun | None, key: str, groups: Sequence[str]
) -> list[str]:
    lines = [
        f"| {key.replace('_', ' ')} | questions | agent accuracy | baseline accuracy "
        "| retrieval hit | citation quote hit | chunks read | turns | cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ids = {r.id for r in run.rows}
    for group in (*groups, "all"):
        rows = [r for r in run.rows if group in ("all", getattr(r, key))]
        if not rows:
            continue
        # Compare like with like: only the questions this run asked.
        base = [
            r
            for r in (baseline.rows if baseline else [])
            if r.id in ids and group in ("all", getattr(r, key))
        ]
        lines.append(
            f"| {group} | {len(rows)} | {_pct(_mean(rows, 'correctness'))} "
            f"| {_pct(_mean(base, 'correctness'))} | {_pct(_mean(rows, 'retrieval_hit'))} "
            f"| {_pct(_mean(rows, 'citation_quote_hit'))} "
            f"| {_num(_mean(rows, 'evidence_chunks'), '.1f')} "
            f"| {_num(_mean(rows, 'turns'), '.1f')} "
            f"| ${_num(_mean(rows, 'cost_usd'), '.3f')} |"
        )
    return lines


def summary_markdown(run: AgentEvalRun, baseline: EvalRun | None = None) -> str:
    rows = run.rows
    limited = [r.id for r in rows if r.agent_status == "limit"]
    ungraded = [r.id for r in rows if r.evaluator_failures]
    s = run.settings
    lines = [
        "# Eval results: agentic-credit-rag",
        "",
        f"Run started {eastern_label(run.started_at_utc)} at commit `{run.git_sha}`: "
        f"{len(rows)} questions, {s['model']} at {s['effort']} effort, at most {s['max_turns']} "
        f"turns and ${s['max_budget_usd']:.2f} per question.",
        "",
        f"**Agent accuracy: {_pct(_mean(rows, 'correctness'))}** "
        "(judge grade: CORRECT 1, PARTIAL 0.5, WRONG 0).",
        "",
        "Baseline: credit-agreement-rag's plain RAG at commit "
        f"`{baseline.git_sha}`, run {eastern_label(baseline.started_at_utc)}."
        if baseline
        else "Baseline: not available yet, so its column reads n/a.",
        "",
        "## By answer type",
        "",
        *_table(run, baseline, "answer_type", ANSWER_TYPES),
        "",
        "## By difficulty",
        "",
        *_table(run, baseline, "difficulty", DIFFICULTIES),
        "",
        "Turns, chunks read and cost are means per question. Retrieval hit counts every chunk the "
        "agent read, often more than the baseline's 8, so read it next to chunks read.",
        "",
        "## Abstentions, limits and errors",
        "",
        "- Correct abstentions on unanswerable questions: "
        f"{_pct(_mean(rows, 'abstained_correctly'))}",
        f"- False abstentions on answerable questions: {_pct(_mean(rows, 'false_abstention'))}",
        f"- Hit the turn or budget limit (scored 0): {', '.join(limited) or 'none'}",
        f"- Refused: {sum(r.agent_status == 'refused' for r in rows)}. "
        f"Errors: {sum(r.agent_status == 'error' for r in rows)}.",
        "- Citations dropped because the agent never read that chunk: "
        f"{sum(r.invalid_citations for r in rows)}",
        f"- Not graded because the judge failed: {', '.join(ungraded) or 'none'}",
        "",
        "## Cost",
        "",
        f"- Agent: ${run.agent_cost_usd:.2f}, as reported by the Agent SDK.",
        f"- Judge: ${run.judge_cost_usd:.2f}, from its tokens at list price.",
        "",
        "## Per question",
        "",
        "| id | difficulty | type | grade | status | tool calls | chunks read | cost | reason |",
        "|---|---|---|---:|---|---:|---:|---:|---|",
    ]
    for r in rows:
        reason = (r.judge_reason or r.error or "").replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {r.id} | {r.difficulty} | {r.answer_type} "
            f"| {_num(r.scores.get('correctness'), 'g')} | {r.agent_status} "
            f"| {sum(r.tool_calls.values())} | {r.scores['evidence_chunks']:g} "
            f"| ${r.scores['cost_usd']:.3f} | {reason} |"
        )
    return "\n".join(lines) + "\n"


def load_baseline(path: Path) -> EvalRun | None:
    """credit-agreement-rag's committed baseline results, once they are copied here."""
    return EvalRun.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None


def write_agent_results(
    run: AgentEvalRun, results_dir: Path, baseline: EvalRun | None = None
) -> tuple[Path, Path]:
    """Write ``<UTC timestamp>-<commit>.json`` and ``.md``, and return both paths."""
    results_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{run.started_at_utc.astimezone(UTC):%Y%m%dT%H%M%SZ}-{run.git_sha}"
    payload = run.model_dump(mode="json")
    payload["totals"] = {
        "accuracy": _mean(run.rows, "correctness"),
        "agent_cost_usd": round(run.agent_cost_usd, 4),
        "judge_cost_usd": round(run.judge_cost_usd, 4),
    }
    json_path, md_path = results_dir / f"{stem}.json", results_dir / f"{stem}.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(summary_markdown(run, baseline), encoding="utf-8")
    return json_path, md_path
