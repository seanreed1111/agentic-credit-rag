from __future__ import annotations

import pytest

from agentic_credit_rag.cli import build_parser


def test_help_runs(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args(["--help"])
    assert exit_info.value.code == 0
    assert "Quantum Corp" in capsys.readouterr().out
