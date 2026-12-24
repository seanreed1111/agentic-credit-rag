from __future__ import annotations

from datetime import date

import pytest

from agentic_credit_rag.models import NO_FILTER, Chunk, SearchFilter

CHUNK = Chunk(
    chunk_id="a16:00001",
    doc_id="a16",
    title="Sixteenth Amendment",
    doc_date=date(2026, 6, 1),
    section_label=None,
    header="[Sixteenth Amendment | 2026-06-01 | -]",
    text="text",
    search_text="text",
    first_block=0,
    last_block=0,
)


@pytest.mark.parametrize(
    ("where", "allowed"),
    [
        (NO_FILTER, True),
        (SearchFilter(doc_ids=frozenset({"a16", "base"})), True),
        (SearchFilter(doc_ids=frozenset({"base"})), False),
        (SearchFilter(doc_ids=frozenset()), False),
        (SearchFilter(after=date(2026, 6, 1), before=date(2026, 6, 1)), True),  # inclusive
        (SearchFilter(after=date(2026, 6, 2)), False),
        (SearchFilter(before=date(2026, 5, 31)), False),
    ],
)
def test_filter_allows(where: SearchFilter, allowed: bool) -> None:
    assert where.allows(CHUNK) is allowed


def test_only_a_filter_with_nothing_set_is_empty() -> None:
    assert NO_FILTER.is_empty
    assert not SearchFilter(doc_ids=frozenset()).is_empty
