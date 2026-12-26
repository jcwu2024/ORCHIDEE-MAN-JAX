"""Public single-site command and historical spelling must bind the same scan."""

import os
import sys

import pytest

from research.compact_physics import __main__ as default
from research.compact_physics import candidate, scope, unified


@pytest.mark.parametrize("site", (*scope.D5, *scope.D6))
def test_public_station_command_resolves_archives_only(site, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["entry", "--case", site, "--cpu", "20"])
    monkeypatch.setenv("ORCHIDEE_HYBRID_CAMPAIGN", "stale-parent")
    monkeypatch.delitem(sys.modules, "research.monthly_coarse_graining.multisoil_common")
    calls = []
    monkeypatch.setattr(unified, "main", lambda: calls.append(os.environ["ORCHIDEE_HYBRID_CAMPAIGN"]))
    assert candidate.main is default.main
    default.main()
    assert calls == ["" if site in scope.D5 else "expand_837c9fb5"]


def test_stale_imports_cannot_rebind_a_station(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["entry", "--case", "249.0-113.0"])
    monkeypatch.setitem(sys.modules, "research.monthly_coarse_graining.multisoil_common", object())
    with pytest.raises(RuntimeError, match="fresh process"):
        default.main()


@pytest.mark.parametrize("args", [[], ["--case", "unknown"], ["--case", "141.0-075.0", "--thermal", "warm"]])
def test_no_station_guess_or_thermal_selector(args, monkeypatch, tmp_path, capsys):
    cli = ["entry", "--root", str(tmp_path), "--output", "unused", "--cache", "unused", "--cpu", "20"]
    monkeypatch.setattr(sys, "argv", [*cli, *args])
    monkeypatch.setenv("ORCHIDEE_HYBRID_CAMPAIGN", "")
    monkeypatch.delitem(sys.modules, "research.monthly_coarse_graining.multisoil_common")
    with pytest.raises(SystemExit) as exc:
        default.main()
    assert exc.value.code == 2
    assert ("--thermal" if "--thermal" in args else "--case") in capsys.readouterr().err
