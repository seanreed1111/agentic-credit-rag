"""Retrieval scores on the 91-question eval set. Free and repeatable: no Claude calls."""

from __future__ import annotations

from collections.abc import Sequence

from credit_agreement_rag.evalset import EvalQuestion
from credit_agreement_rag.evaluation import quotes_found
from pydantic import BaseModel

from agentic_credit_rag.protocols import Retriever


class RetrievalRow(BaseModel):
    id: str
    difficulty: str
    answer_type: str
    # How many of the best chunks it takes to hold the gold quotes: 1 when the first one does,
    # None when the top k don't.
    rank: int | None
    retrieved_ids: list[str]


class RetrievalReport(BaseModel):
    """recall@k: how often a single search puts the gold quotes in its top k chunks."""

    k: int
    rows: list[RetrievalRow]

    def recall(self, answer_type: str | None = None) -> float | None:
        rows = [r for r in self.rows if answer_type in (None, r.answer_type)]
        return sum(r.rank is not None for r in rows) / len(rows) if rows else None


async def evaluate_retrieval(
    questions: Sequence[EvalQuestion], retriever: Retriever, *, k: int
) -> RetrievalReport:
    """One search per answerable question, using the question itself as the query.

    A hit is the baseline's ``retrieval_hit``: the retrieved chunks hold the gold quote, ignoring
    case, quote style and whitespace, or every quote and filing when the question needs several.
    """
    rows = []
    for q in questions:
        if not q.answerable:
            continue
        hits = await retriever.search(q.question, k=k)
        rank = next((n for n in range(1, len(hits) + 1) if quotes_found(q, hits[:n])), None)
        rows.append(
            RetrievalRow(
                id=q.id,
                difficulty=q.difficulty,
                answer_type=q.answer_type,
                rank=rank,
                retrieved_ids=[h.chunk.chunk_id for h in hits],
            )
        )
    return RetrievalReport(k=k, rows=rows)


def format_retrieval_report(report: RetrievalReport) -> str:
    def line(label: str, rows: Sequence[RetrievalRow]) -> str:
        hits = sum(r.rank is not None for r in rows)
        return f"{label:<10}{hits:>4} of {len(rows):<4}{hits / len(rows):>6.0%}"

    lines = [f"recall@{report.k}: are the gold quotes in the top {report.k} chunks?", ""]
    for answer_type in ("static", "changed"):
        rows = [r for r in report.rows if r.answer_type == answer_type]
        if rows:
            lines.append(line(answer_type, rows))
    if report.rows:
        lines.append(line("all", report.rows))
    missed = [r.id for r in report.rows if r.rank is None]
    if missed:
        lines += ["", f"Missed: {', '.join(missed)}"]
    return "\n".join(lines)
