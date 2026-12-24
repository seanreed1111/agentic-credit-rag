"""Fails if any code reads or writes environment variables directly.

All configuration goes through agentic_credit_rag.settings.Settings, built once at startup.
Ruff's banned-api rule catches `os.environ` and friends. This test also catches aliases such
as `from os import environ`, pytest's monkeypatch.setenv, a second BaseSettings subclass, and
the parts of credit-agreement-rag that build settings of their own.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
FORBIDDEN_NAMES = {
    "environ",
    "environb",
    "getenv",
    "getenvb",
    "putenv",
    "unsetenv",
    "setenv",
    "delenv",
    "EdgarSettings",
}
FORBIDDEN_MODULES = {"credit_agreement_rag.settings", "credit_agreement_rag.cli"}
SOURCE_FILES = sorted((ROOT / "src").rglob("*.py"))
FILES = sorted([*SOURCE_FILES, *(ROOT / "tests").rglob("*.py")])


def _violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[str] = []
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Attribute):
            names = [node.attr]
        elif isinstance(node, ast.Name):
            names = [node.id]
        elif isinstance(node, ast.alias):
            names = [node.name]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
        found += [
            f"{path.name}:{getattr(node, 'lineno', '?')} uses {name}"
            for name in names
            if name in FORBIDDEN_NAMES | FORBIDDEN_MODULES
        ]
    return found


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_direct_environment_access(path: Path) -> None:
    assert _violations(path) == []


def test_only_one_settings_class_in_the_package() -> None:
    classes = [
        f"{path.name}:{node.name}"
        for path in SOURCE_FILES
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ClassDef)
        and any(getattr(base, "id", None) == "BaseSettings" for base in node.bases)
    ]
    assert classes == ["settings.py:Settings"]


def test_the_check_catches_violations(tmp_path: Path) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text(
        "import os\n"
        "from os import getenv\n"
        "key = os.environ['X']\n"
        "from credit_agreement_rag import settings\n"
        "from credit_agreement_rag.cli import main\n"
    )
    assert sorted(_violations(bad)) == [
        "bad.py:2 uses getenv",
        "bad.py:3 uses environ",
        "bad.py:4 uses credit_agreement_rag.settings",
        "bad.py:5 uses credit_agreement_rag.cli",
    ]
