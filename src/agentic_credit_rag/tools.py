"""The agent's tools, as plain async functions. Serving them to the agent is planned."""

from __future__ import annotations

from collections.abc import Sequence
from xml.sax.saxutils import quoteattr

from agentic_credit_rag.models import ScoredChunk, SearchChunksInput, SearchFilter
from agentic_credit_rag.protocols import DocumentCatalog, Retriever


class ToolInputError(ValueError):
    """The input can't be used as given. The message tells the agent how to fix it."""


async def search_chunks(
    args: SearchChunksInput, *, retriever: Retriever, catalog: DocumentCatalog, default_k: int
) -> list[ScoredChunk]:
    """The best-matching chunks, best first, from the filings the filters allow."""
    if not args.query.strip():
        raise ToolInputError("query is blank; say what to look for")
    if args.doc_ids is not None:
        known = [d.doc_id for d in catalog.documents()]
        unknown = sorted(set(args.doc_ids) - set(known))
        if unknown or not args.doc_ids:
            problem = f"unknown doc_ids: {', '.join(unknown)}" if unknown else "doc_ids is empty"
            raise ToolInputError(f"{problem}. Use any of: {', '.join(known)}")
    if args.after and args.before and args.after > args.before:
        raise ToolInputError(f"after ({args.after}) is later than before ({args.before})")
    where = SearchFilter(
        doc_ids=None if args.doc_ids is None else frozenset(args.doc_ids),
        after=args.after,
        before=args.before,
    )
    return await retriever.search(args.query, k=args.k or default_k, where=where)


def format_chunks(hits: Sequence[ScoredChunk]) -> str:
    """Hits as the agent reads them: each in a <chunk> tag that carries its id and source.

    A closing tag inside a filing's text is escaped, so document text can't end its own tag
    and pass for something else.
    """
    if not hits:
        return "No chunks found. The filters may exclude every filing."
    blocks = []
    for hit in hits:
        c = hit.chunk
        attributes = " ".join(
            f"{name}={quoteattr(value)}"
            for name, value in (
                ("id", c.chunk_id),
                ("document", c.title),
                ("date", c.doc_date.isoformat()),
                ("section", c.section_label or "-"),
                ("score", f"{hit.score:.3f}"),
            )
        )
        text = c.text.replace("</chunk", "&lt;/chunk")
        blocks.append(f"<chunk {attributes}>\n{text}\n</chunk>")
    return "\n\n".join(blocks)
