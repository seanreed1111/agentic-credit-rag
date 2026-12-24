from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from agentic_credit_rag.keys import SettingsKeyProvider, StaticKeyProvider
from agentic_credit_rag.settings import Settings
from tests.fakes import FAKE_KEY, make_settings


def test_defaults_match_the_baseline_and_opt_ins_are_off() -> None:
    s = make_settings()
    # credit-agreement-rag's defaults at the pinned commit; chunk ids depend on the first three.
    assert (s.embedding_model, s.chunk_words, s.chunk_overlap_words, s.top_k) == (
        "nomic-ai/nomic-embed-text-v1.5",
        400,
        60,
        8,
    )
    assert (s.model, s.effort, s.judge_model, s.judge_effort) == (
        "claude-opus-5-5",
        "medium",
        "claude-opus-5-5",
        "low",
    )
    assert (s.max_turns, s.max_budget_usd) == (12, 0.50)
    assert s.logs_prompts is False
    assert s.tests_use_live_api is False
    assert s.index_dir == Path("data/index/plain")


def test_reads_a_dotenv_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "ANTHROPIC_API_KEY=sk-ant-api03-FAKEFAKEFAKE\n"
        'ACR_EDGAR_USER_AGENT="acr/0.1 Test Person test@example.com"\n'
        "CRA_TOP_K=3\n"  # credit-agreement-rag's prefix is ignored here
    )
    s = Settings(_env_file=env_file)
    assert s.edgar_user_agent == "acr/0.1 Test Person test@example.com"
    assert s.top_k == 8
    assert s.anthropic_api_key is not None
    assert s.anthropic_api_key.get_secret_value() == FAKE_KEY.get_secret_value()


def test_the_key_never_shows_in_repr() -> None:
    assert "FAKEFAKEFAKE" not in repr(make_settings(ANTHROPIC_API_KEY=FAKE_KEY))


@pytest.mark.parametrize("bad", [{"max_budget_usd": 0}, {"max_turns": 0}, {"top_k": 21}])
def test_rejects_limits_out_of_range(bad: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        make_settings(**bad)


def test_key_providers() -> None:
    assert SettingsKeyProvider(make_settings()).api_key() is None
    assert SettingsKeyProvider(make_settings(ANTHROPIC_API_KEY=FAKE_KEY)).api_key() == FAKE_KEY
    assert StaticKeyProvider(FAKE_KEY).api_key() == FAKE_KEY
