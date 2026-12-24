"""One real question to the real agent, on the real index. Costs up to about ACR_MAX_BUDGET_USD.

It checks the plumbing, not the answer: whether the answer is right is the eval's job.
"""

from __future__ import annotations

import pytest
from credit_agreement_rag.evalset import load_questions

from agentic_credit_rag.agent import ask
from agentic_credit_rag.settings import Settings
from agentic_credit_rag.tools import ALL_TOOLS, SEARCH_CHUNKS
from agentic_credit_rag.wiring import build_wiring


@pytest.mark.live
async def test_q23_searches_and_answers(live_settings: Settings) -> None:
    [q23] = load_questions(ids=["Q23"])
    result = await ask(q23.question, await build_wiring(live_settings))
    assert result.status == "ok", f"{result.subtype}: {result.error}"
    assert result.answer is not None  # already validated against the Answer schema
    assert result.tool_calls.get(SEARCH_CHUNKS, 0) >= 1
    assert set(result.tool_calls) <= set(ALL_TOOLS)
    assert len(result.trace) == sum(result.tool_calls.values())
    assert result.evidence and result.cost_usd > 0
