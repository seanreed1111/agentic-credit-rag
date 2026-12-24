"""Asks the agent one question and turns however the run ended into an ``AgentResult``."""

from __future__ import annotations

from collections import Counter

import structlog
from claude_agent_sdk import AssistantMessage, ClaudeSDKError, ResultMessage, ToolUseBlock
from credit_agreement_rag.answering import keep_valid_citations
from pydantic import ValidationError

from agentic_credit_rag.evidence import EvidenceLog
from agentic_credit_rag.models import AgentResult, AgentStatus, Answer
from agentic_credit_rag.options import build_options, make_trace_hooks
from agentic_credit_rag.tools import make_credit_server
from agentic_credit_rag.wiring import Wiring

log = structlog.get_logger()

LIMIT_SUBTYPES = {"error_max_turns", "error_max_budget_usd"}
# Claude Code delivers structured output through a tool call of this name. It is how the answer
# comes back, not something the agent chose to do, so it isn't counted.
STRUCTURED_OUTPUT_TOOL = "StructuredOutput"
# The model name on messages Claude Code writes itself, such as "API Error: ...".
SYNTHETIC_MODEL = "<synthetic>"


async def ask(question: str, wiring: Wiring) -> AgentResult:
    """Run the agent on one question. Failures come back as a status, not an exception."""
    settings = wiring.settings
    evidence = EvidenceLog()
    server = make_credit_server(
        wiring.retriever, wiring.catalog, evidence, default_k=settings.top_k
    )
    options = build_options(settings, wiring.key_provider, server, make_trace_hooks(evidence))

    final: ResultMessage | None = None
    served: str | None = None
    calls: Counter[str] = Counter()
    failure: str | None = None
    try:
        async with wiring.runner.session(options) as session:
            async for message in session.send(question):
                if isinstance(message, AssistantMessage):
                    if message.model != SYNTHETIC_MODEL:
                        served = message.model
                    calls.update(b.name for b in message.content if isinstance(b, ToolUseBlock))
                elif isinstance(message, ResultMessage):
                    final = message
    except ClaudeSDKError as exc:
        # The CLI may exit with an error after it has already reported how the run ended; that
        # report says more than the exception does.
        failure = str(exc)
    del calls[STRUCTURED_OUTPUT_TOOL]

    outcome = _outcome(final, failure, evidence)
    result = outcome.model_copy(
        update={
            "model_served": served,
            "tool_calls": dict(calls),
            "evidence": evidence.hits(),
            "trace": evidence.tool_calls,
        }
    )
    log.info(
        "question_finished",
        status=result.status,
        subtype=result.subtype,
        turns=result.num_turns,
        tool_calls=result.tool_calls,
        chunks_read=len(evidence),
        cost_usd=result.cost_usd,
        **({"question": question} if settings.logs_prompts else {}),
    )
    return result


def _outcome(
    final: ResultMessage | None, failure: str | None, evidence: EvidenceLog
) -> AgentResult:
    """Classify how the run ended, and check the answer's citations against the evidence."""
    if final is None:
        return AgentResult(status="error", error=failure or "the agent ended without a result")

    def ended(status: AgentStatus, error: str | None = None, **more: object) -> AgentResult:
        return AgentResult.model_validate(
            {
                "status": status,
                "error": error,
                "subtype": final.subtype,
                "num_turns": final.num_turns,
                "cost_usd": final.total_cost_usd or 0.0,
                "duration_ms": final.duration_ms,
                "session_id": final.session_id,
                **more,
            }
        )

    reported = "; ".join(final.errors or []) or final.result
    if final.subtype in LIMIT_SUBTYPES:
        return ended("limit", reported or final.subtype)
    if final.stop_reason == "refusal":
        return ended("refused", reported or "the model declined to answer")
    if final.is_error:
        return ended("error", reported or final.subtype)
    if final.structured_output is None:
        return ended("error", "no structured answer")
    try:
        draft = Answer.model_validate(final.structured_output)
    except ValidationError as exc:
        return ended("error", f"the answer doesn't match the schema: {exc.errors()[0]['msg']}")
    answer, invalid = keep_valid_citations(draft, evidence.ids())
    return ended("ok", answer=answer, invalid_citations=invalid)
