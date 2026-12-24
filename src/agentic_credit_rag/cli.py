"""The ``acr`` command. ``main()`` is the only place configuration is read."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Callable, Sequence

import httpx2
from credit_agreement_rag.evalset import DEFAULT_QUESTIONS, EvalQuestion, load_questions
from credit_agreement_rag.pipeline import IndexStats
from credit_agreement_rag.protocols import Embedder

from agentic_credit_rag import __version__
from agentic_credit_rag.corpus import (
    CorpusNotReadyError,
    build_plain_index,
    fetch_corpus,
    load_index,
    make_embedder,
)
from agentic_credit_rag.evaluation import evaluate_retrieval, format_retrieval_report
from agentic_credit_rag.settings import Settings

EmbedderFactory = Callable[[Settings], Embedder]


class UsageError(Exception):
    """The command line asks for something that doesn't exist."""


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

    evaluate = commands.add_parser("eval", help="score retrieval on the 36 questions")
    evaluate.add_argument(
        "--retrieval-only",
        action="store_true",
        required=True,
        help="recall@k with one search per question; free (the full eval is planned)",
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


async def run(
    args: argparse.Namespace,
    settings: Settings,
    *,
    embedder_factory: EmbedderFactory = make_embedder,
) -> int:
    """Run one command and return the process exit code."""
    try:
        if args.command == "corpus":
            await _fetch(args, settings)
        elif args.command == "index":
            await _index(settings, embedder_factory(settings))
        elif args.command == "eval":
            await _eval_retrieval(args, settings, embedder_factory(settings))
    except (CorpusNotReadyError, UsageError) as exc:
        print(f"acr: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()  # the one place configuration is read
    return asyncio.run(run(args, settings))


if __name__ == "__main__":
    sys.exit(main())
