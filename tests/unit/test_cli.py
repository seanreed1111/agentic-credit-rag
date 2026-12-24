"""The acr command end to end on the fixture corpus, with a hashing embedder."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from credit_agreement_rag.embedding import HashEmbedder
from credit_agreement_rag.judging import ClaudeJudge, FakeJudge

from agentic_credit_rag.cli import UsageError, build_parser, make_judge, run
from agentic_credit_rag.settings import Settings
from tests.conftest import FIXTURES, FixtureCorpus
from tests.fakes import (
    FAKE_KEY,
    SEARCH,
    FakeRunner,
    answers,
    calls,
    ends,
    make_question,
    make_settings,
)

FISCAL = "When does the fiscal year end?"
RUNNER = FakeRunner(
    {
        FISCAL: [calls(SEARCH, query="fiscal year", k=20), answers("March 31.", "a16:00002")],
        "Too hard?": [ends("error_max_turns", errors=["Reached maximum number of turns (12)"])],
    }
)


@pytest.fixture
def repo(corpus: FixtureCorpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """A folder laid out like the repo root, as the working directory."""
    shutil.copy(FIXTURES / "documents.toml", tmp_path / "corpus" / "documents.toml")
    (tmp_path / "evals").mkdir()
    question = make_question(
        "Q02", FISCAL, quote="Change its fiscal year from March 31", answer="March 31."
    )
    (tmp_path / "evals" / "questions.jsonl").write_text(question.model_dump_json() + "\n")
    monkeypatch.chdir(tmp_path)
    return corpus.settings


async def _run(settings: Settings, *argv: str) -> int:
    args = build_parser().parse_args(argv)
    return await run(
        args,
        settings,
        embedder_factory=lambda _: HashEmbedder(),
        judge_factory=lambda _: FakeJudge(),
        runner=RUNNER,
    )


async def test_index_then_score_retrieval(
    repo: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    assert await _run(repo, "index") == 0
    out = capsys.readouterr().out
    assert "a16" in out and "total" in out
    assert await _run(repo, "eval", "--retrieval-only", "--ids", "Q02") == 0
    assert "1 of 1" in capsys.readouterr().out


async def test_ask(repo: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    await _run(repo, "index")
    capsys.readouterr()
    assert await _run(repo, "ask", FISCAL) == 0
    out = capsys.readouterr().out
    assert "March 31." in out
    assert "a16:00002  Sixteenth Amendment, 2026-06-01, " in out
    assert "1 tool calls" in out and "$0.020" in out

    assert await _run(repo, "ask", "Too hard?") == 1
    assert "No answer (limit): Reached maximum number of turns (12)" in capsys.readouterr().out


async def test_eval_writes_both_results_files(
    repo: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    await _run(repo, "index")
    capsys.readouterr()
    assert await _run(repo, "eval") == 0
    printed = capsys.readouterr()
    assert "Agent accuracy: 100%" in printed.out
    assert "about $0.50 at most, plus the judge" in printed.err
    [json_path] = Path("evals/results").glob("*.json")
    [md_path] = Path("evals/results").glob("*.md")
    assert json.loads(json_path.read_text())["rows"][0]["tool_calls"] == {SEARCH: 1}
    assert "| Q02 |" in md_path.read_text()


def test_the_judge_needs_a_key() -> None:
    with pytest.raises(UsageError, match="ANTHROPIC_API_KEY"):
        make_judge(make_settings())
    assert isinstance(make_judge(make_settings(ANTHROPIC_API_KEY=FAKE_KEY)), ClaudeJudge)


async def test_errors_are_one_line_on_stderr(
    repo: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    assert await _run(repo, "eval", "--retrieval-only") == 1
    assert "acr: no index at" in capsys.readouterr().err
    assert await _run(repo, "eval", "--retrieval-only", "--ids", "Q99") == 1
    assert "acr: unknown question ids: Q99" in capsys.readouterr().err
    assert await _run(make_settings(), "corpus", "fetch") == 1
    assert "ACR_EDGAR_USER_AGENT" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv", [["--help"], ["corpus", "fetch", "--help"], ["ask", "--help"], ["eval", "--help"]]
)
def test_help_runs(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args(argv)
    assert exit_info.value.code == 0
    assert "usage: acr" in capsys.readouterr().out
