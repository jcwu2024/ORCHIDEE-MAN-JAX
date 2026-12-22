"""Synthetic B24b native LAI timing, allocation response and primary group checks."""

from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_leaf_probe as probe
from research.monthly_coarse_graining import bridge_leaf_report as report


def test_protocol_and_paths():
    assert probe.protocol_digest() == probe.PLAN_SHA
    assert probe.location("R", "leaf_pair", 71) == probe.Path("R") / probe.BASE / "leaf_pair/leaf/71"
    assert report.report_path("R") == probe.Path("R") / probe.BASE / "leaf/report"
    assert (
        probe.options(["--root", "R", "--cache", "C", "--output", "O", "--cpu", "21", "--kind", "report"]).kind
        == "report"
    )
    with pytest.raises(ValueError):
        probe.location("R", "joint", 43)


def synthetic_trace():
    n = 2190
    clock = 35040 + 48 * np.arange(1, n + 1)
    carbon = np.r_[2.0, np.zeros(11)]
    lai = np.asarray(0.0153 * carbon[0])
    state = SimpleNamespace(clock=35040, plant=SimpleNamespace(carbon=carbon, lai=lai))
    end = SimpleNamespace(clock=clock[-1], plant=state.plant)
    case = SimpleNamespace(state=state, days=SimpleNamespace(end_clock=clock))
    obs = np.zeros((n, 6))
    table = np.linspace(0.0, 1.0, 21)
    fields = {
        "clock": clock,
        "obs": obs,
        "carbon.valid": np.ones(n, dtype=bool),
        "carbon.live_carbon": np.full(n, 2.0),
        "carbon.death": np.zeros(n),
        "carbon.turnover": np.zeros(n),
        "carbon.negative_half_hours": np.zeros(n, dtype=int),
        "active": np.zeros(n, dtype=int),
        "min_q": np.zeros(n),
        "min_soil": np.full(n, 273.15),
        "leaf.lai": np.full(n, lai),
        "leaf.carbon_end": np.full(n, carbon[0]),
        "leaf.half_gpp": np.zeros((n, 48)),
        "leaf.half_active": np.zeros((n, 48), dtype=bool),
        "leaf.layers": probe.canopy.layers(np.full(n, lai), table),
    }
    for j, name in enumerate(("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")):
        fields["carbon." + name] = obs[:, j]
    final = {"column.clock": np.asarray(clock[-1]), "column.plant.carbon": carbon, "column.plant.lai": lai}
    audit = probe.daily_run.audit(fields, state, end)
    return case, table, fields, final, audit


def test_actual_entry_lai_and_native_strict_day_logic():
    case, table, fields, final, _ = synthetic_trace()
    probe.validate_trace(fields, final, case, table, "strict")
    mutated = dict(fields, **{"leaf.lai": fields["leaf.lai"].copy()})
    mutated["leaf.lai"][1] += 0.1
    with pytest.raises(AssertionError):
        probe.validate_trace(mutated, final, case, table, "signed")
    negative = {k: v.copy() for k, v in fields.items()}
    negative["leaf.half_gpp"][10, 0] = -1.0
    negative["leaf.half_active"][10, 0] = True
    negative["active"][10] = 1
    negative["carbon.negative_half_hours"][10] = 1
    negative["obs"][10, 0] = -1.0
    probe.validate_trace(negative, final, case, table, "signed")
    with pytest.raises(ValueError, match="strict native"):
        probe.validate_trace(negative, final, case, table, "strict")


def test_full_response_and_no_response_preserve_missing_baseline():
    physical = np.ones(2190)
    model = physical + 0.1
    result = report.gpp_scores(physical, model, is_response=True)["full6"]
    assert result["mae"] == pytest.approx(36.5)
    assert result["zero_mae"] == pytest.approx(365)
    unavailable = report.gpp_scores(physical, None, is_response=True)["full6"]
    assert unavailable["mae"] is None and unavailable["zero_mae"] == 365
    arms = {"alloc_minus": {"gpp": physical}, "alloc_plus": {"gpp": 3 * physical}}
    np.testing.assert_array_equal(report.response(arms, "gpp"), 2 * physical)
    arms["alloc_plus"] = None
    assert report.response(arms, "gpp") is None


def synthetic_rows():
    rows = []
    for group, planned in probe.GROUPS.items():
        for kind in report.KINDS:
            for seed in probe.SEEDS:
                for backend in probe.BACKENDS:
                    for i in range(planned):
                        upstream = group == "legacy" and i == 7
                        status = "upstream_failed" if upstream else "ok"
                        error = 6.0 if kind == "joint" else 5.0 if kind == "leaf" else 4.0
                        lai = error
                        if group == "training" and kind == "leaf_pair" and seed == 71 and backend == "signed":
                            lai = 0.5 if i < 19 else 7.0
                        rows.append(
                            dict(
                                group=group,
                                kind=kind,
                                seed=seed,
                                backend=backend,
                                period="full6",
                                site=f"{group}-{i}",
                                physical_admitted=not upstream,
                                base_status=status,
                                minus_status=status,
                                plus_status=status,
                                physical_response_gpp=None if upstream else 10.0,
                                zero_response_mae=None if upstream else 10.0,
                                lai_mae=None if upstream or (kind == "joint" and backend == "strict") else lai,
                                wrong_layer_rate=None
                                if upstream or (kind == "joint" and backend == "strict")
                                else error / 10,
                                base_gpp_mae=None if upstream else error,
                                alloc_response_gpp_mae=None if upstream else error,
                            )
                        )
    return rows


def select(rows, **key):
    return next(r for r in rows if all(r[k] == v for k, v in key.items()))


def test_four_signed_gates_require_each_seed_complete_majority():
    rows = report.pair_summary(report.pair_sites(synthetic_rows()))
    gate, stable = report.gates(rows)
    assert len(gate) == 6 and len(stable) == 3
    primary = select(
        rows, group="training", comparison="leaf_pair_vs_joint", seed=71, backend="signed", metric="lai_mae"
    )
    assert primary["common"] == 38 and primary["improved"] == 19 and primary["mean_lower"]
    assert not primary["passed"]
    assert not select(stable, comparison="leaf_pair_vs_joint")["stable"]
    assert select(stable, comparison="leaf_vs_joint")["stable"]
    strict = select(rows, group="training", comparison="leaf_vs_joint", seed=43, backend="strict", metric="lai_mae")
    assert strict["common"] == 0 and strict["passed"] is None
    zero = select(
        rows, group="training", comparison="leaf_vs_zero", seed=43, backend="signed", metric="alloc_response_gpp_mae"
    )
    assert zero["common"] == 38 and zero["improved"] == 38 and zero["passed"] is None
    legacy = select(rows, group="legacy", comparison="leaf_vs_joint", seed=43, backend="signed", metric="base_gpp_mae")
    assert legacy["planned"] == 8 and legacy["required"] == legacy["common"] == 7 and legacy["passed"] is None


def test_raw_success_failure_and_trace_readback(tmp_path):
    case, table, fields, final, audit = synthetic_trace()
    row = dict(status="ok", **audit, negative=[], attempt_cpu_s=1.0, attempt_wall_s=1.0)
    failed = dict(status="failed", reason="synthetic strict failure", attempt_cpu_s=1.0, attempt_wall_s=1.0)
    for backend in probe.BACKENDS:
        (tmp_path / backend).mkdir()
    probe.weak.persist(tmp_path / "signed", "base", fields, final, row)
    outcomes = dict(strict=(None, None, failed), signed=(fields, final, row))
    entry = dict(strict=failed, signed=row, comparison=probe.weak.overlap(**outcomes), reference={"daily": "physical"})
    values, attempts = report.read_new_arm(tmp_path, case, table, entry, "leaf", 43, "training", "s", "base")
    assert values["strict"] is None
    np.testing.assert_array_equal(values["signed"]["lai"], fields["leaf.lai"])
    assert attempts[0]["status"] == "failed"
    assert attempts[1]["status"] == "ok"
    entry["comparison"]["status"] = "changed"
    with pytest.raises(ValueError, match="complete signed/strict"):
        report.read_new_arm(tmp_path, case, table, entry, "leaf", 43, "training", "s", "base")


def test_scan_records_the_entering_lai_and_not_the_next_day(monkeypatch):
    import jax.numpy as jnp

    from research.monthly_coarse_graining import rooted_model

    Plant = namedtuple("Plant", ("carbon", "lai"))
    State = namedtuple("State", ("plant",))
    initial = State(Plant(jnp.r_[2.0, jnp.zeros(11)], jnp.asarray(0.0306)))
    site = SimpleNamespace(heat=SimpleNamespace(njsc=jnp.asarray([2])), initial_roots=jnp.r_[0.0, jnp.full(10, 0.1)])
    monkeypatch.setattr(rooted_model, "encode", lambda p, norm, days: days)

    def step(site, state, params, day, p, norm, *, trace):
        assert trace
        carbon = state.plant.carbon.at[0].add(1.0)
        new = State(Plant(carbon, 0.0153 * carbon[0]))
        exchange = SimpleNamespace(gpp=jnp.full(48, state.plant.lai), assimilate=jnp.ones(48, dtype=bool))
        return new, (new.plant.lai, None, exchange)

    end, (daily, leaf) = probe.scan_trace(site, initial, jnp.ones(4), jnp.arange(3), None, None, step)
    np.testing.assert_allclose(leaf["lai"], 0.0153 * np.array([2.0, 3.0, 4.0]), atol=1e-14)
    np.testing.assert_allclose(leaf["carbon_end"], [3.0, 4.0, 5.0])
    np.testing.assert_allclose(daily, 0.0153 * np.array([3.0, 4.0, 5.0]), atol=1e-14)
    np.testing.assert_allclose(end.plant.lai, 0.0153 * 5.0)


def test_both_success_compare_native_daily_and_actual_leaf_arrays(tmp_path):
    case, table, fields, final, audit = synthetic_trace()
    outcomes = {}
    entry = {"reference": {"daily": "physical"}}
    for backend in probe.BACKENDS:
        (tmp_path / backend).mkdir()
        row = dict(status="ok", **audit, negative=[], attempt_cpu_s=1.0, attempt_wall_s=1.0)
        probe.weak.persist(tmp_path / backend, "base", fields, final, row)
        outcomes[backend] = (fields, final, row)
        entry[backend] = row
    entry["comparison"] = probe.weak.overlap(**outcomes)
    assert entry["comparison"]["passed"]
    assert entry["comparison"]["daily"]["leaf.lai"] == 0.0
    assert entry["comparison"]["daily"]["leaf.half_gpp"] == 0.0
    assert entry["comparison"]["final"]["column.plant.carbon"] == 0.0
    values, attempts = report.read_new_arm(tmp_path, case, table, entry, "leaf", 43, "training", "s", "base")
    np.testing.assert_array_equal(values["strict"]["gpp"], values["signed"]["gpp"])
    assert all(r["overlap_passed"] for r in attempts)
