"""B16 read the original synthetic arrays, daily checks and failure slots independently."""

from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_weak_readback as readback
from research.monthly_coarse_graining import daily_run, independent_response, signed_audit, weak_directions


def synthetic_site(folder):
    n = 2190
    clock = 35040 + 48 * np.arange(1, n + 1)
    carbon = np.zeros(12)
    state = SimpleNamespace(clock=35040, plant=SimpleNamespace(carbon=carbon))
    end = SimpleNamespace(clock=clock[-1], plant=state.plant)
    case = SimpleNamespace(state=state, days=SimpleNamespace(end_clock=clock))
    obs = np.zeros((n, 6))
    fields = {
        "clock": clock,
        "obs": obs,
        "carbon.valid": np.ones(n, dtype=bool),
        "carbon.live_carbon": np.zeros(n),
        "carbon.death": np.zeros(n),
        "carbon.turnover": np.zeros(n),
        "active": np.zeros(n, dtype=int),
        "min_q": np.zeros(n),
        "min_soil": np.full(n, 273.15),
    }
    for j, channel in enumerate(("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")):
        fields["carbon." + channel] = obs[:, j]
    final = {"column.clock": np.asarray(clock[-1]), "column.plant.carbon": carbon}
    good = dict(status="ok", **daily_run.audit(fields, state, end), negative=[])
    bad = dict(status="failed", reason="synthetic failure")
    actual = {arm: obs.copy() for arm in independent_response.ARM_NAMES}
    item = dict(arms={})
    for backend in weak_directions.BACKENDS:
        (folder / backend).mkdir()
        item[backend] = weak_directions.score_site(actual, {"base": obs}, folder / f"{backend}-response.npz")
    for arm in independent_response.ARM_NAMES:
        outcomes = {}
        item["arms"][arm] = attempts = {}
        for backend in weak_directions.BACKENDS:
            report = dict(good if arm == "base" else bad)
            attempts[backend] = report
            if arm == "base":
                weak_directions.persist(folder / backend, arm, fields, final, report)
                outcomes[backend] = (fields, final, report)
            else:
                outcomes[backend] = (None, None, report)
        attempts["comparison"] = weak_directions.overlap(**outcomes)
    return case, actual, item


def test_independent_readback_checks_terminal_daily_archives_and_failed_slots(tmp_path):
    case, actual, item = synthetic_site(tmp_path)
    physical = readback.read_site(tmp_path, case, actual, item)
    assert set(physical["arrays"]) == set(independent_response.ARM_NAMES)
    assert physical["central"]["first_three"]["resp"]["physical_norm"] == 0.0
    assert item["arms"]["base"]["comparison"]["tolerance"] == signed_audit.ATOL
    item["strict"]["windows"]["first_three"]["physical"]["pairs"]["resp"]["center_norm"] = 1.0
    with pytest.raises(ValueError, match="projected response"):
        readback.read_site(tmp_path, case, actual, item)
    item["strict"]["windows"]["first_three"]["physical"]["pairs"]["resp"]["center_norm"] = 0.0
    unexpected = tmp_path / "strict" / "failed-arm.npz"
    unexpected.write_bytes(b"an unreported failed forecast archive")
    with pytest.raises(ValueError, match="archive inventory"):
        readback.read_site(tmp_path, case, actual, item)
    unexpected.unlink()
    actual["base"][0, 0] = 1.0
    with pytest.raises(AssertionError):
        readback.read_site(tmp_path, case, actual, item)
