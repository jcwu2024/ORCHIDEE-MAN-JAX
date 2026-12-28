"""Offline diagnostics must reproduce rather than replace the platform gate."""

import numpy as np
import pytest

from research.compact_physics.supply import pilot_evidence as ev


def test_nontransitive_thermal_agreement_does_not_issue_a_pass():
    shape = (730, 48, 2)
    full = {"stempdiag": np.full(shape, 303.5)}
    first = {k: x.copy() for k, x in full.items()}
    second = {k: x.copy() for k, x in full.items()}
    first["stempdiag"][21, 24, :] -= 2e-8
    second["stempdiag"][21, 24, :] += 3e-8
    for trial in (first, second):
        assert not ev.paired(full, trial)["beyond"]
    assert ev.paired(first, second)["beyond"] == 2
    events = ev.differences(first, second, full)
    assert [(e["clock"], e["year"], e["doy"], e["step"], e["layer"]) for e in events] == [
        (1033, 1961, 22, 25, 1),
        (1033, 1961, 22, 25, 2),
    ]
    assert all(e["windows"] < e["full"] < e["linux"] and e["difference"] > e["limit"] for e in events)
    assert ev.differences(first, first, full) == []


def test_diagnostic_requires_unchanged_archive(tmp_path):
    path = tmp_path / "replaced.tar"
    path.write_bytes(b"not the observed archive")
    with pytest.raises(ValueError, match="changed file"):
        ev.read(path)
