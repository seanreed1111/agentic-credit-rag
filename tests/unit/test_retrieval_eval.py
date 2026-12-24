"""recall@k on made-up questions over the fixture index."""

from __future__ import annotations

from agentic_credit_rag.corpus import LoadedIndex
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
