"""``python -m modelmeter`` runs the same CLI as the ``modelmeter`` script."""

from __future__ import annotations

import runpy

import pytest

from modelmeter import __version__


def test_python_dash_m_runs_cli(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["modelmeter", "--version"])

    with pytest.raises(SystemExit) as excinfo:
        runpy.run_module("modelmeter", run_name="__main__")

    assert excinfo.value.code == 0
    assert f"modelmeter {__version__}" in capsys.readouterr().out
