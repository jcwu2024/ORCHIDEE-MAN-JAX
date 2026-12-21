from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_pair_process as p
from research.monthly_coarse_graining import bridge_pair_process_summary as s


def test_carbon_components_share_physical_base_scale_and_both_arms():
    floors = np.array(s.shared_score.FLOOR)
    teacher = {a: np.zeros((365, 6)) for a in s.audit.ARMS}
    forecast = {a: np.tile(floors * (2 + i), (365, 1)) for i, a in enumerate(s.audit.ARMS)}
    score = s.carbon_components(teacher, forecast)
    assert score["A"] == pytest.approx(4.0)
    assert score["B"] == pytest.approx(2.0)
    assert score["D"] == pytest.approx(2.5)
    for var in s.shared_score.OBS:
        assert score[f"A_{var}"] == pytest.approx(4.0)
        assert score[f"B_{var}"] == pytest.approx(2.0)
        assert score[f"D_{var}"] == pytest.approx(2.5)
        for i, arm in enumerate(s.audit.ARMS[1:], start=1):
            assert score[f"D_{arm}_{var}"] == pytest.approx(i)
    unchanged_response = {a: np.tile(floors * 2, (365, 1)) for a in s.audit.ARMS}
    assert s.carbon_components(teacher, unchanged_response)["D"] == 0


def test_base_score_noleap_month_means_and_last_stock():
    teacher = {a: np.zeros((365, 6)) for a in s.audit.ARMS}
    forecast = {a: np.zeros((365, 6)) for a in s.audit.ARMS}
    forecast["base"][0, 0] = 31
    forecast["base"][31, 0] = 28
    forecast["base"][0, 2] = 99  # excludes the within-year stock
    forecast["base"][-1, 2] = 3
    score = s.carbon_components(teacher, forecast)
    assert score["B_GPP"] == pytest.approx(np.sqrt(2 / 12) / 0.25)
    assert score["B_AGB"] == pytest.approx(3.0)


def test_pairwise_common_sites_and_factorial_interaction():
    sites = ["x", "y"]
    levels = {"extended": 10, "grouped": 8, "base": 6, "response": 5, "joint": 4}
    scores = {
        (m, seed, site): dict(B=value + (site == "y"))
        for m, value in levels.items()
        for seed in p.SEEDS
        for site in sites
        if (m, seed, site) != ("response", 71, "y")
    }
    absolute, pairs, interactions = s.comparisons(scores, sites, ("B",))

    def pick(rows, **fields):
        return next(r for r in rows if all(r[k] == v for k, v in fields.items()))

    first = pick(pairs, seed=71, cohort="all58", baseline="grouped", candidate="base")
    assert first["n"] == 2 and first["lower"] == 2 and first["delta"] == -2
    second = pick(pairs, seed="both", cohort="all58", baseline="grouped", candidate="response")
    assert second["n"] == 1 and second["missing"] == "y" and second["lower"] == 1
    interaction = pick(interactions, seed=71, cohort="all58")
    assert interaction["n"] == 1 and interaction["interaction"] == 1 and interaction["higher"] == 1
    assert pick(absolute, seed=71, cohort="all58", mode="extended")["n"] == 2


def test_training_gates_enforce_58_and_minimum_improved_sites_per_seed():
    sites = [str(i) for i in range(58)]
    scores = {(m, seed, site): dict(B=1.0, D=1.0) for m in s.MODES for seed in p.SEEDS for site in sites}
    for seed in p.SEEDS:
        for i, site in enumerate(sites):
            if i < 30:
                scores["base", seed, site]["B"] = 0.0
                scores["joint", seed, site]["B"] = 0.0
                scores["joint", seed, site]["D"] = 0.0
            if i < 29:
                scores["response", seed, site]["D"] = 0.0
    del scores["joint", 71, sites[-1]]
    _, pairs, _ = s.comparisons(scores, sites, ("B", "D"))
    gates = {(r["candidate"], r["metric"], r["seed"]): r for r in s.training_gates(pairs)}
    assert gates["base", "B", 43]["passed"]
    assert not gates["response", "D", 43]["passed"]
    assert gates["joint", "B", 43]["passed"]
    assert not gates["joint", "B", 71]["passed"]


def test_scope_rejects_incomplete_or_different_continuation():
    data = SimpleNamespace(rows=["x", "y"], extended=["x"])
    start = dict(report="old", network=dict(seed=43))
    meta = dict(
        objective="joint",
        contract=dict(seed=43, protocol=p.PLAN_SHA, years={"x": 24, "y": 6}),
        task="expanded",
        mode="extended",
        variant="m48",
        runtime={},
        physics=p.trace.replay.PHYSICS,
        completed=p.UPDATES,
        rate=0.0001,
        network=start["network"],
        starting=start,
    )
    p.check_fit(meta, "joint", 43, {}, data, start)
    with pytest.raises(ValueError, match="scope"):
        p.check_fit(dict(meta, completed=231), "joint", 43, {}, data, start)
    with pytest.raises(ValueError, match="continuation"):
        p.check_fit(dict(meta, starting=dict(report="another")), "joint", 43, {}, data, start)


def test_registered_output_and_protocol(tmp_path):
    options = SimpleNamespace(root=tmp_path, objective="joint", seed=43, output=tmp_path / p.BASE / "process/joint/43")
    p.check_registration(options)
    options.output = options.output.parent / "71"
    with pytest.raises(ValueError, match="registered"):
        p.check_registration(options)


def test_carbon_packet_clock_and_closure(tmp_path):
    path = tmp_path / "arm.npz"
    clock = 35040 + 48 * np.arange(1, s.audit.DAYS + 1)
    obs = np.tile([2.0, 1.0, 10.0, 10.0, 0.25, 0.75], (s.audit.DAYS, 1))
    np.savez(path, obs=obs, clock=clock)
    np.testing.assert_array_equal(s.read_carbon(path), obs)
    np.savez(path, obs=obs, clock=clock + 48)
    with pytest.raises(AssertionError):
        s.read_carbon(path)
    obs[:, 5] = 0
    np.savez(path, obs=obs, clock=clock)
    with pytest.raises(ValueError, match="closure"):
        s.read_carbon(path)
