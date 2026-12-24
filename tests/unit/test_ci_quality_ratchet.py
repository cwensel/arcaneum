"""The CI ratchet must count unformatted files, and fail loudly when it cannot."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "ci_quality_ratchet.py"


@pytest.fixture
def ratchet():
    spec = importlib.util.spec_from_file_location("ci_quality_ratchet", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stub_ruff(monkeypatch, ratchet, returncode, stdout):
    monkeypatch.setattr(
        ratchet,
        "run_check",
        lambda command: subprocess.CompletedProcess(command, returncode, stdout, ""),
    )


def test_format_count_counts_each_unformatted_file_once(monkeypatch, ratchet):
    diagnostics = [
        {"code": "unformatted", "filename": "a.py"},
        {"code": "unformatted", "filename": "b.ipynb", "cell": 1},
        {"code": "unformatted", "filename": "b.ipynb", "cell": 2},
    ]
    _stub_ruff(monkeypatch, ratchet, 1, json.dumps(diagnostics))
    assert ratchet.format_count()[0] == 2


def test_format_count_is_zero_when_clean(monkeypatch, ratchet):
    _stub_ruff(monkeypatch, ratchet, 0, "[]")
    assert ratchet.format_count()[0] == 0


@pytest.mark.parametrize("stdout", ["[]", "", "Would reformat: a.py\n"])
def test_format_count_errors_when_failure_yields_no_files(monkeypatch, ratchet, stdout):
    _stub_ruff(monkeypatch, ratchet, 1, stdout)
    assert ratchet.format_count()[0] == -1
