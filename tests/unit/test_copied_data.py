"""The files copied from credit-agreement-rag are intact and match the pinned dependency."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from credit_agreement_rag.corpus import load_manifest, sha256_file
from credit_agreement_rag.evalset import load_questions

ROOT = Path(__file__).parents[2]
SOURCE = (ROOT / "corpus" / "SOURCE.md").read_text(encoding="utf-8")


def test_copied_files_match_the_recorded_hashes() -> None:
    recorded = dict(re.findall(r"^\| `([^`]+)` \| `[^`]+` \| `([0-9a-f]{64})` \|$", SOURCE, re.M))
    assert set(recorded) == {"corpus/documents.toml", "evals/questions.jsonl"}
    assert {name: sha256_file(ROOT / name) for name in recorded} == recorded


def test_recorded_commit_is_the_pinned_commit() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    rev = pyproject["tool"]["uv"]["sources"]["credit-agreement-rag"]["rev"]
    assert f"- Commit: `{rev}`" in SOURCE


def test_manifest_lists_the_19_filings_oldest_first() -> None:
    entries = load_manifest(ROOT / "corpus" / "documents.toml")
    assert len(entries) == 19
    assert [e.doc_date for e in entries] == sorted(e.doc_date for e in entries)


def test_eval_set_has_36_questions() -> None:
    questions = load_questions(ROOT / "evals" / "questions.jsonl")
    assert len(questions) == 36
    assert sum(q.answerable for q in questions) == 33
    assert sum(q.answer_type == "changed" for q in questions) == 13
