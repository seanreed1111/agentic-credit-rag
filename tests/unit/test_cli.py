"""The acr command end to end on the fixture corpus, with a hashing embedder."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from credit_agreement_rag.embedding import HashEmbedder

from agentic_credit_rag.cli import build_parser, run
from agentic_credit_rag.settings import Settings
from tests.conftest import FIXTURES, FixtureCorpus
from tests.fakes import make_question, make_settings


@pytest.fixture
def repo(corpus: FixtureCorpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """A folder laid out like the repo root, as the working directory."""
    shutil.copy(FIXTURES / "documents.toml", tmp_path / "corpus" / "documents.toml")
    (tmp_path / "evals").mkdir()
    question = make_question(
        "Q02", "When does the fiscal year end?", quote="Change its fiscal year from March 31"
    )
    (tmp_path / "evals" / "questions.jsonl").write_text(question.model_dump_json() + "\n")
    monkeypatch.chdir(tmp_path)
    return corpus.settings


async def _run(settings: Settings, *argv: str) -> int:
    args = build_parser().parse_args(argv)
    return await run(args, settings, embedder_factory=lambda _: HashEmbedder())


async def test_index_then_score_retrieval(
    repo: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    assert await _run(repo, "index") == 0
    out = capsys.readouterr().out
    assert "a16" in out and "total" in out
    assert await _run(repo, "eval", "--retrieval-only", "--ids", "Q02") == 0
    assert "1 of 1" in capsys.readouterr().out


async def test_errors_are_one_line_on_stderr(
    repo: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    assert await _run(repo, "eval", "--retrieval-only") == 1
    assert "acr: no index at" in capsys.readouterr().err
    assert await _run(repo, "eval", "--retrieval-only", "--ids", "Q99") == 1
    assert "acr: unknown question ids: Q99" in capsys.readouterr().err
    assert await _run(make_settings(), "corpus", "fetch") == 1
    assert "ACR_EDGAR_USER_AGENT" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["--help"], ["corpus", "fetch", "--help"], ["eval", "--help"]])
def test_help_runs(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args(argv)
    assert exit_info.value.code == 0
    assert "usage: acr" in capsys.readouterr().out
