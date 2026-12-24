"""The ``acr`` command. ``main()`` is the only place configuration is read."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import httpx2
import structlog
from credit_agreement_rag.evalset import DEFAULT_QUESTIONS, EvalQuestion, load_questions
from credit_agreement_rag.judging import ClaudeJudge
from credit_agreement_rag.pipeline import IndexStats
from credit_agreement_rag.protocols import Embedder, Judge

from agentic_credit_rag import __version__
from agentic_credit_rag.agent import ask
from agentic_credit_rag.corpus import (
    CorpusNotReadyError,
    build_plain_index,
    fetch_corpus,
    load_index,
    make_embedder,
)
from agentic_credit_rag.evaluation import (
    load_baseline,
    run_agent_eval,
    summary_markdown,
    write_agent_results,
)
from agentic_credit_rag.keys import SettingsKeyProvider
from agentic_credit_rag.models import AgentResult
from agentic_credit_rag.protocols import AgentRunner
from agentic_credit_rag.retrieval_eval import evaluate_retrieval, format_retrieval_report
from agentic_credit_rag.settings import Settings
from agentic_credit_rag.wiring import build_wiring

RESULTS_DIR = Path("evals/results")
BASELINE_RESULTS = Path("evals/baseline/credit-agreement-rag-baseline-v1.json")

EmbedderFactory = Callable[[Settings], Embedder]
JudgeFactory = Callable[[Settings], Judge]


class UsageError(Exception):
    """The command can't run as given. The message says why."""


def make_judge(settings: Settings) -> Judge:
    from anthropic import AsyncAnthropic  # imported here: only the full eval needs it

    key = SettingsKeyProvider(settings).api_key()
    if key is None:
        raise UsageError("the eval's judge needs ANTHROPIC_API_KEY; put it in .env")
    client = AsyncAnthropic(api_key=key.get_secret_value())
    return ClaudeJudge(client, model=settings.judge_model, effort=settings.judge_effort)


def _question_ids(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="acr", description="Ask an agent about the Quantum Corp term loan filings."
    )
    parser.add_argument("--version", action="version", version=f"acr {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    corpus = commands.add_parser("corpus", help="manage the downloaded filings")
    corpus_commands = corpus.add_subparsers(dest="corpus_command", required=True)
    fetch = corpus_commands.add_parser("fetch", help="download the 19 filings from SEC EDGAR")
    fetch.add_argument("--force", action="store_true", help="refetch files that match the lock")

    commands.add_parser("index", help="parse, chunk and embed the filings on this machine")

    question = commands.add_parser("ask", help="ask the agent one question (calls Claude; billed)")
    question.add_argument("question")

    evaluate = commands.add_parser(
        "eval", help="score the agent on the 36 questions (calls Claude; billed)"
    )
    evaluate.add_argument(
        "--retrieval-only",
        action="store_true",
        help="only recall@k, with one search per question and no Claude calls; free",
    )
    evaluate.add_argument("--ids", type=_question_ids, help="only these questions, e.g. Q02,Q23")
    return parser


def format_index_stats(stats: IndexStats) -> str:
    lines = [f"{'filing':<8}{'words':>10}{'chunks':>8}"]
    lines += [f"{d.doc_id:<8}{d.words:>10,}{d.chunks:>8,}" for d in stats.docs]
    lines.append(f"{'total':<8}{stats.total_words:>10,}{stats.total_chunks:>8,}")
    return "\n".join(lines)


def _load_questions(ids: list[str] | None) -> list[EvalQuestion]:
    try:
        return load_questions(DEFAULT_QUESTIONS, ids=ids)
    except ValueError as exc:  # unknown ids
        raise UsageError(str(exc)) from exc


async def _fetch(args: argparse.Namespace, settings: Settings) -> None:
    async with httpx2.AsyncClient(timeout=60.0, follow_redirects=True) as client:
        report = await fetch_corpus(settings, client, force=args.force)
    print(
        f"Fetched {len(report.fetched)}, skipped {len(report.skipped)} already downloaded. "
        f"Files are in {settings.raw_dir}/. Commit corpus/manifest.lock.json."
    )


async def _index(settings: Settings, embedder: Embedder) -> None:
    print(
        f"Embedding with {settings.embedding_model} on CPU. The first run downloads the model "
        f"(about 0.52 GB) to {settings.models_dir}/."
    )
    print(format_index_stats(await build_plain_index(settings, embedder)))
    print(f"Saved {settings.index_dir}/")


async def _eval_retrieval(args: argparse.Namespace, settings: Settings, embedder: Embedder) -> None:
    questions = _load_questions(args.ids)
    index = await load_index(settings, embedder)
    report = await evaluate_retrieval(questions, index.retriever, k=settings.top_k)
    print(format_retrieval_report(report))


def format_result(result: AgentResult) -> str:
    """The answer, where each citation comes from, and what the agent did to get there."""
    if result.answer is None:
        lines = [f"No answer ({result.status}): {result.error}"]
    else:
        lines = [result.answer.answer]
        if result.answer.not_in_documents:
            lines.append("(The agent says the documents don't contain this.)")
        cited = {h.chunk.chunk_id: h.chunk for h in result.evidence}
        if result.answer.citations:
            lines += ["", "Citations:"]
        for chunk_id in result.answer.citations:
            c = cited[chunk_id]
            lines.append(f"  {chunk_id}  {c.title}, {c.doc_date}, {c.section_label or '-'}")
    lines += [
        "",
        f"{sum(result.tool_calls.values())} tool calls, {len(result.evidence)} chunks read, "
        f"{result.num_turns} turns, {result.duration_ms / 1000:.1f} s, ${result.cost_usd:.3f}",
    ]
    if result.invalid_citations:
        lines.append(
            f"Dropped {result.invalid_citations} citation(s) to chunks the agent never read."
        )
    return "\n".join(lines)


async def _ask(
    question: str, settings: Settings, embedder: Embedder, runner: AgentRunner | None
) -> int:
    wiring = await build_wiring(settings, embedder=embedder, runner=runner)
    result = await ask(question, wiring)
    print(format_result(result))
    return 0 if result.status == "ok" else 1


async def _eval_agent(
    args: argparse.Namespace,
    settings: Settings,
    embedder: Embedder,
    runner: AgentRunner | None,
    judge: Judge,
) -> None:
    questions = _load_questions(args.ids)
    baseline = load_baseline(BASELINE_RESULTS)
    wiring = await build_wiring(settings, embedder=embedder, runner=runner)
    print(
        f"Asking {len(questions)} questions with a ${settings.max_budget_usd:.2f} budget each, "
        f"about ${settings.max_budget_usd * len(questions):.2f} at most, plus the judge.",
        file=sys.stderr,
    )
    run = await run_agent_eval(questions, wiring=wiring, judge=judge)
    paths = write_agent_results(run, RESULTS_DIR, baseline)
    print(summary_markdown(run, baseline).split("## Per question")[0].rstrip())
    print(f"\nWrote {paths[0]} and {paths[1]}")


async def run(
    args: argparse.Namespace,
    settings: Settings,
    *,
    embedder_factory: EmbedderFactory = make_embedder,
    judge_factory: JudgeFactory = make_judge,
    runner: AgentRunner | None = None,
) -> int:
    """Run one command and return the process exit code. Tests replace the parts they fake."""
    try:
        if args.command == "corpus":
            await _fetch(args, settings)
        elif args.command == "index":
            await _index(settings, embedder_factory(settings))
        elif args.command == "ask":
            return await _ask(args.question, settings, embedder_factory(settings), runner)
        elif args.command == "eval" and args.retrieval_only:
            await _eval_retrieval(args, settings, embedder_factory(settings))
        elif args.command == "eval":
            judge = judge_factory(settings)
            await _eval_agent(args, settings, embedder_factory(settings), runner, judge)
    except (CorpusNotReadyError, UsageError) as exc:
        print(f"acr: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()  # the one place configuration is read
    # Logs go to stderr, so a command's output can be piped or saved on its own.
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(sys.stderr))
    return asyncio.run(run(args, settings))


if __name__ == "__main__":
    sys.exit(main())
