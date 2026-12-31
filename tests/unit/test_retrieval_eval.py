"""recall@k on made-up questions over the fixture index."""

from __future__ import annotations

from datetime import date

from agentic_credit_rag.corpus import LoadedIndex
from agentic_credit_rag.models import NO_FILTER, Chunk, ScoredChunk, SearchFilter
from agentic_credit_rag.retrieval_eval import evaluate_retrieval, format_retrieval_report
from tests.fakes import make_question


async def test_recall_counts_answerable_questions_only(index: LoadedIndex) -> None:
    questions = [
        make_question(
            "Q01",
            "What is the Maturity Date?",
            quote="shall mean with respect to all Loans, September 18, 2028",
            answer_type="changed",
        ),
        make_question(
            "Q02", "When does the fiscal year end?", quote="Change its fiscal year from March 31"
        ),
        make_question("Q03", "What is the Applicable Margin?", quote="shall mean 99.00% per annum"),
        make_question("Q04", "Is there a leverage ratio?", quote="", answer_type="not_in_docs"),
    ]
    report = await evaluate_retrieval(questions, index.retriever, k=20)
    assert [r.id for r in report.rows] == ["Q01", "Q02", "Q03"]
    assert report.rows[0].rank is not None and report.rows[2].rank is None
    assert report.recall("changed") == 1.0
    assert report.recall("static") == 0.5
    text = format_retrieval_report(report)
    assert "recall@20" in text and "2 of 3" in text and "Missed: Q03" in text


async def test_no_answerable_questions_is_not_a_crash(index: LoadedIndex) -> None:
    only = [make_question("Q04", "?", quote="", answer_type="not_in_docs")]
    report = await evaluate_retrieval(only, index.retriever, k=8)
    assert report.recall() is None and format_retrieval_report(report)


class FixedRetriever:
    """Always returns the same chunks, best first."""

    def __init__(self, *chunks: tuple[str, str]) -> None:
        self.hits = [
            ScoredChunk(
                chunk=Chunk(
                    chunk_id=f"{doc_id}:{i:05d}",
                    doc_id=doc_id,
                    title=doc_id,
                    doc_date=date(2024, 8, 13),
                    section_label=None,
                    header=f"[{doc_id}]",
                    text=text,
                    search_text=text,
                    first_block=0,
                    last_block=0,
                ),
                score=1.0,
            )
            for i, (doc_id, text) in enumerate(chunks)
        ]

    async def search(
        self, query: str, *, k: int, where: SearchFilter = NO_FILTER
    ) -> list[ScoredChunk]:
        return self.hits[:k]


async def test_a_question_that_needs_two_filings_is_a_hit_once_both_are_found() -> None:
    question = make_question("Q61", "What did the Fourteenth change?", quote="June 30, 2025")
    both = question.model_copy(
        update={
            "evidence": {"a13": ["three (3) Business Days"], "a14": ["June 30, 2025"]},
            "sources_needed": "all",
        }
    )
    retriever = FixedRetriever(
        ("a14", "the later of June 30, 2025"),
        ("a16", "within three (3) Business Days"),  # the right words in the wrong filing
        ("a13", "no more than three (3) Business Days"),
    )
    ranks = {k: (await evaluate_retrieval([both], retriever, k=k)).rows[0].rank for k in (2, 3)}
    assert ranks == {2: None, 3: 3}
    assert (await evaluate_retrieval([question], retriever, k=2)).rows[0].rank == 1
