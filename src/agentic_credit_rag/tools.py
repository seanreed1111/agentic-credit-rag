"""The agent's tools: plain async functions, and the in-process MCP server that serves them.

``@tool`` and ``create_sdk_mcp_server`` run the tools inside this Python process, so they can
share the loaded index. The agent sees each one as ``mcp__credit__<name>``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from xml.sax.saxutils import quoteattr

from claude_agent_sdk import McpSdkServerConfig, ToolAnnotations, create_sdk_mcp_server, tool
from pydantic import ValidationError

from agentic_credit_rag.evidence import EvidenceLog
from agentic_credit_rag.models import ScoredChunk, SearchChunksInput, SearchFilter
from agentic_credit_rag.protocols import DocumentCatalog, Retriever

SERVER_NAME = "credit"
SEARCH_CHUNKS = f"mcp__{SERVER_NAME}__search_chunks"
ALL_TOOLS = (SEARCH_CHUNKS,)

# Claude Code saves a tool result over its size limit to a file and shows the model a preview.
# This agent has no Read tool to open that file, so the limit is raised far past the largest
# search: 20 chunks of up to 480 words, about 60,000 characters of prose and more for tables.
READ_ONLY = ToolAnnotations(readOnlyHint=True, maxResultSizeChars=500_000)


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


def _result(text: str, *, is_error: bool = False) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "is_error": is_error}


def _explain(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in e['loc']) or 'input'}: {e['msg']}" for e in exc.errors()
    )


def make_credit_server(
    retriever: Retriever, catalog: DocumentCatalog, evidence: EvidenceLog, *, default_k: int
) -> McpSdkServerConfig:
    """The ``credit`` server for one question. Every chunk it returns goes into ``evidence``.

    Bad input comes back as an error result the agent can read and correct.
    """

    @tool(
        "search_chunks",
        "Search the loan agreement and its amendments. Returns the best-matching passages with "
        "their chunk id, document, date and section. Filter by filing or date to look at one "
        "version of the agreement.",
        # A schema dict, never the model class: the SDK turns a Pydantic class into an empty
        # schema.
        SearchChunksInput.model_json_schema(),
        annotations=READ_ONLY,
    )
    async def search_chunks_tool(args: dict[str, Any]) -> dict[str, Any]:
        try:
            hits = await search_chunks(
                SearchChunksInput.model_validate(args),
                retriever=retriever,
                catalog=catalog,
                default_k=default_k,
            )
        except ValidationError as exc:
            return _result(f"Invalid input. {_explain(exc)}", is_error=True)
        except ToolInputError as exc:
            return _result(f"Invalid input. {exc}", is_error=True)
        evidence.add(hits)
        return _result(format_chunks(hits))

    return create_sdk_mcp_server(name=SERVER_NAME, version="1.0.0", tools=[search_chunks_tool])
