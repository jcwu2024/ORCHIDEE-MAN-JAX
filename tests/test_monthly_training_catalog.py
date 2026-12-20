from typing import NamedTuple

import numpy as np
import pytest

from research.monthly_coarse_graining import training_catalog as catalog


class Fields(NamedTuple):
    humrel: object
    shumdiag: object


def inputs():
    rows = {(site, 6): ("existing", None, None, {"site": site}) for site in ("x", "y", "z")}
    for site in ("x", "z"):
        rows[site, 24] = ("original_long", None, None, {"site": site})
    return {"10A": ["x", "y"], "10B": ["z"]}, rows, {}


def test_inaccessible_windows_and_partitions_fail_before_io():
    window = catalog.TrainingWindows("10A", inputs(), None)
    assert list(window.rows) == ["x", "y"] and window.extended == ("x",)
    assert ("z", 24) not in window.paths
    for code, years in (("z", 6), ("z", 24), ("y", 24), ("x", 48), ("x", 1)):
        with pytest.raises(ValueError, match="unavailable"):
            window.case(code, years)
    with pytest.raises(ValueError, match="ordinary arm"):
        window.read("x", "extra")
    with pytest.raises(ValueError, match="group"):
        catalog.TrainingWindows("outside", inputs(), None)


def test_normalization_material_is_group_local_six_year_only(monkeypatch):
    window = catalog.TrainingWindows("10A", inputs(), None)
    monkeypatch.setattr(window, "read", lambda s, a, n: (None, (s, a, n), None))
    assert list(window.normalization_samples()) == [(s, a, 6) for s in ("x", "y") for a in catalog.ARMS]


def fake(years):
    n = years * 365
    obs = np.zeros((n, 6))
    fields = Fields(np.ones(n), np.ones(n))
    z = catalog.shared_data.joint.Target(obs, fields, np.ones(n), np.ones(n))
    return np.ones(1), np.ones(2), np.ones(4), np.arange(n), z


def test_trained_prefix_compares_state_clock_and_target_signs():
    a, b = fake(6), fake(24)
    b[-1].obs[2190:, 0] = 1
    assert catalog.paired(a, b)["target"]["max_abs"] == 0
    b[-1].obs[2189, 0] = -1e-15
    with pytest.raises(AssertionError):
        catalog.paired(a, b)
    for i in range(4):
        b = fake(24)
        b[i][0] += 1
        with pytest.raises(ValueError, match="prefix changed"):
            catalog.paired(a, b)
    b = fake(24)
    b[-1].obs[0, 2] = 1.1e-8
    with pytest.raises(ValueError, match="prefix changed"):
        catalog.paired(a, b)
