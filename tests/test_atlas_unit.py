"""Annual overlay is bounded to existing controls and the authorized last array."""

from pathlib import Path

import pytest

from research.monthly_coarse_graining import atlas_unit as unit


def test_bounds():
    for k in range(4, 40):
        assert unit.bounds(k, 0) == (1961, "-")
        with pytest.raises(KeyError):
            unit.bounds(k, 1)
    for k in range(4):
        with pytest.raises(ValueError):
            unit.bounds(k, 0)
        year, pin = unit.bounds(k, 1)
        assert year == 1962 + int(k == 1) and len(bytes.fromhex(pin)) == 32


def test_identical_slurm_resources():
    here = Path(unit.__file__).parent

    def directives(name):
        return [x for x in (here / name).read_text("utf-8").splitlines() if x.startswith("#SBATCH")]

    assert directives("atlas.sh") == directives("atlas_unit.sh")
    assert "#SBATCH --no-requeue" in directives("atlas_unit.sh")
    assert "#SBATCH --time=06:00:00" in directives("atlas_unit.sh")


def test_free_memory(monkeypatch):
    monkeypatch.setattr(unit.psutil, "virtual_memory", lambda: type("Memory", (), {"available": 21 * 2**30})())
    assert unit.headroom()[0] == 21.0
