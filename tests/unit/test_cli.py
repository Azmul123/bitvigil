"""Unit tests for the BitVigil CLI."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from bitvigil import __version__
from bitvigil.cli import main


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant encountered: {token}")


@pytest.mark.unit
def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert f"bitvigil {__version__}" in captured.out


@pytest.mark.unit
def test_no_args_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main([])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "bitvigil" in captured.out
    assert "doctor" in captured.out


@pytest.mark.unit
def test_doctor_text_output(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["doctor"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert f"BitVigil Doctor — v{__version__}" in captured.out
    assert "Phases 1-11" in captured.out
    assert "Optional extras:" in captured.out
    assert "Dependencies:" in captured.out


@pytest.mark.unit
def test_doctor_json_is_strict_rfc8259(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["doctor", "--json"])
    captured = capsys.readouterr()
    assert exit_code == 0
    payload = json.loads(captured.out, parse_constant=_reject_constant)
    assert payload["bitvigil_version"] == __version__
    assert isinstance(payload["dependencies"], list)
    assert payload["total_ram_gb"] is None or math.isfinite(payload["total_ram_gb"])
