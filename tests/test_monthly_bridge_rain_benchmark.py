"""Synthetic B20 dispatch, gradient, warm-order, memory and comparison checks."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_rain_benchmark as b


def test_registered_rain_switches_and_shared_kernel_identity():
    assert b.MODES == ("old", "today", "weather", "living")
    expected = {"today": [False, False], "weather": [True, False], "living": [True, True]}
    assert b.sha(b.PLAN) == b.PLAN_SHA
    for kind, (original, candidate) in b.KERNELS.items():
        assert b.kernel(f"old.{kind}", original, None) == (f"old.{kind}", original)
        for mode, flags in expected.items():
            head = b.Feedback({}, np.asarray(flags, dtype=bool))
            np.testing.assert_array_equal(head.flags, b.rain.flags(mode))
            assert b.kernel(f"{mode}.{kind}", original, head) == (f"rain.{kind}", candidate)
            with pytest.raises(ValueError):
                b.kernel(f"{mode}.{kind}", candidate, head)
            for wrong in (np.asarray(flags, dtype=int), np.bool_(False), np.asarray([True, False, True])):
                with pytest.raises(ValueError):
                    b.kernel(f"{mode}.{kind}", original, b.Feedback({}, wrong))
            with pytest.raises(ValueError):
                b.kernel(f"{mode}.{kind}", original, b.Feedback({}, ~head.flags))
            with pytest.raises(ValueError):
                b.kernel(f"old.{kind}", original, head)
    assert b.process_path("R", "old", 43) == b.Path("R") / b.BASE.parent / "trace/extended/43"
    assert b.process_path("R", "living", 71) == b.Path("R") / b.BASE / "process/living/71"


def test_rain_integration_arguments_log_derivatives_and_nonzero_projection():
    core, feedback = {"core": 1.0}, b.Feedback({"head": 2.0}, b.rain.flags("living"))
    a = jnp.arange(312, dtype=jnp.float64).reshape(78, 4) / 100
    theta = jnp.array([0.4, 0.6, 0.02, 3.0], dtype=jnp.float64)
    point = jnp.array([0.01, -0.01, 0.0, 0.1], dtype=jnp.float64)

    def integrate(site, column, params, days, p, norm, flags, *, trace, remat, signed):
        assert trace and remat and signed
        assert (site, column, days, norm) == (1, 2, 3, 4)
        assert p == {"m48": core, "rain": feedback.head}
        np.testing.assert_array_equal(flags, [True, True])
        return column, (
            SimpleNamespace(obs=a @ (params**2)),
            SimpleNamespace(end=7, roots=8),
            SimpleNamespace(gpp=9, assimilate=10),
        )

    args = (1, 2, theta, 3, core, 4, feedback)

    def synthetic_forward(logs, *values):
        return b.advance_with(integrate, logs, *values)[1].obs

    weights = b.projection(np.linspace(0.1, 3.0, 78))
    correct = (theta * jnp.exp(point)) ** 2
    value, jac = b.bench.four_jvps(synthetic_forward, point, *args)
    score, reverse = jax.value_and_grad(lambda x: jnp.vdot(weights, synthetic_forward(x, *args)))(point)
    np.testing.assert_allclose(value, a @ correct, rtol=1e-13)
    np.testing.assert_allclose(jac, 2 * a * correct, rtol=1e-13)
    np.testing.assert_allclose(score, weights @ value, rtol=1e-13)
    np.testing.assert_allclose(reverse, jac.T @ weights, rtol=1e-13)
    assert b.advance_with(integrate, point, *args)[2:] == (7, 8, 9, 10)
    assert np.all(weights > 0)
    with pytest.raises(ValueError):
        b.projection(np.zeros(78))


def test_initial_and_terminal_rain_memory():
    memory = np.r_[np.linspace(-3, 3, 48), np.zeros(12)]
    start = b.rain_memory(memory, "living", initial=True)
    assert start["elements"] == 60 and start["rain_elements"] == 12
    assert start["rain_max"] == 0
    memory[-1] = 3.5
    terminal = b.rain_memory(memory, "weather")
    assert terminal["rain_min"] == 0 and terminal["rain_max"] == 3.5
    assert terminal["rain_sha"] != start["rain_sha"]
    assert terminal["sha"] != start["sha"]
    for mode, initial in (("today", False), ("living", True)):
        with pytest.raises(AssertionError):
            b.rain_memory(memory, mode, initial=initial)
    invalid = memory.copy()
    invalid[-2] = -0.001
    for values in (invalid, memory[:48], memory.astype(np.float32)):
        with pytest.raises(ValueError):
            b.rain_memory(values, "living")


def sample_record():
    return dict(
        seeds={
            str(seed): dict(
                models={
                    mode: dict(
                        agreement=dict(
                            reverse_max_absolute=0.0, reverse_ok=True, fd_missing=0, each_entry_any_step=True
                        ),
                        fd_failures=[],
                        timings={k: dict(cpu_s=dict(median=1.0)) for k in ("forward", "jvp", "vjp")},
                    )
                    for mode in b.MODES
                }
            )
            for seed in b.SEEDS
        }
    )


def test_per_seed_gate_uses_only_forward_and_reverse_speed_and_complete_derivatives():
    data = sample_record()
    models = data["seeds"]["71"]["models"]
    models["today"]["timings"]["jvp"]["cpu_s"]["median"] = 2.0
    models["today"]["timings"]["forward"]["cpu_s"]["median"] = 1.25
    models["weather"]["timings"]["vjp"]["cpu_s"]["median"] = 1.25001
    models["today"]["agreement"]["fd_missing"] = 1
    models["weather"]["fd_failures"] = [{}]
    models["living"]["agreement"]["reverse_ok"] = False
    rows = {(r["seed"], r["mode"]): r for r in b.gates(data)}
    assert len(rows) == 8
    assert rows[71, "today"]["time_ok"]
    assert not rows[71, "weather"]["time_ok"]
    assert not rows[71, "today"]["derivatives_ok"]
    assert not rows[71, "weather"]["derivatives_ok"]
    assert not rows[71, "living"]["derivatives_ok"]
    assert all(rows[43, m]["derivatives_ok"] and rows[43, m]["time_ok"] for m in b.MODES)
    models["old"]["timings"]["vjp"]["cpu_s"]["median"] = 0
    with pytest.raises(ValueError, match="CPU time"):
        b.gates(data)
    models.pop("weather")
    with pytest.raises(ValueError, match="missing timed"):
        b.gates(data)


def test_finite_difference_thresholds_and_branch_changes_are_independent():
    jac = np.linspace(0, 1, 312).reshape(78, 4)
    sigma = np.linspace(0.5, 2, 78)
    weights = b.projection(sigma)
    finite = np.stack((jac + 0.1, jac, jac + 0.2))
    result = b.bench.grad.agreement(jac, jac.T @ weights, finite, sigma, weights)
    assert result["reverse_ok"] and result["each_entry_any_step"]
    assert result["fd_misses"][0][0] > 0 and result["fd_misses"][1][0] == 0
    finite[:, 0, 0] = np.nan
    result = b.bench.grad.agreement(jac, jac.T @ weights, finite, sigma, weights)
    assert result["fd_missing"] == 3 and not result["each_entry_any_step"]
    masks = {name: np.zeros((3, 2), dtype=bool) for name in b.bench.probe.MASKS}
    old = SimpleNamespace(**masks)
    changed = SimpleNamespace(**dict(masks, supply=np.array([[False, False], [False, True], [False, False]])))
    events = b.bench.grad.events(old, changed)
    assert not events["observed_fixed"]
    assert events["supply"] == dict(changes=1, days=1, first_day=2)
    assert events["assimilation"]["changes"] == 0


def pair_tables():
    return [
        (
            mode,
            {
                name: [dict(mode=m, seed=s, i=i) for s in b.SEEDS for m in ("old", mode) for i in range(n)]
                for name, n in (("TIMES", 3), ("DIFFERENCES", 12))
            },
        )
        for mode in b.rain.MODES
    ]


def test_original_measurement_appears_once_in_merged_readback():
    pairs = pair_tables()
    rows = b.combine_tables(pairs)
    assert len(rows["TIMES"]) == 24 and len(rows["DIFFERENCES"]) == 96
    for name, n in (("TIMES", 6), ("DIFFERENCES", 24)):
        assert sum(r["mode"] == "old" for r in rows[name]) == n
        assert {r["mode"] for r in rows[name]} == set(b.MODES)
    pairs[-1][1]["TIMES"][0]["i"] = 99
    with pytest.raises(ValueError, match="changed B20 reference"):
        b.combine_tables(pairs)
    with pytest.raises(ValueError, match="all three"):
        b.combine_tables(pairs[:-1])


def test_warm_timing_alternation_balances_four_positions():
    class FakeCache:
        def build(self, key, fn, *args):
            return key, dict(reused=False)

        def call(self, exe, *args):
            return np.zeros(4), dict(cpu_s=1.0, wall_s=1.25)

    for order in (b.MODES, b.MODES[::-1]):
        records = {mode: dict(builds={}, timings={}) for mode in order}
        b.bench.measure(FakeCache(), records, order, {m: () for m in order}, np.ones(78))
        for mode, record in records.items():
            index = order.index(mode)
            for timing in record["timings"].values():
                assert len(timing["measurements"]) == b.bench.REPEATS == 6
                positions = [r["position"] for r in timing["measurements"]]
                assert positions == [index, len(order) - 1 - index] * 3
                assert timing["cpu_s"] == dict(low=1.0, median=1.0, high=1.0)
                assert timing["wall_s"]["median"] == 1.25


def test_process_schema_and_benchmark_memory_proof_on_synthetic_terminal():
    from research.monthly_coarse_graining import bridge_rain_process as process

    assert process.BASE == b.BASE and process.PLAN_SHA == b.PLAN_SHA
    assert tuple(process.MODES) == b.rain.MODES and tuple(process.SEEDS) == b.SEEDS
    assert {"bridge_rain_process", "bridge_rain_fit", "bridge_rain_benchmark"} <= set(b.sources())
    memory = np.r_[np.zeros(48), np.linspace(0, 3, 12)]
    fields = {
        "column.memory": memory,
        "column.roots": np.r_[0.0, np.full(10, 0.1)],
        "column.humrel": np.asarray(0.3),
        "column.qsurf": np.asarray(0.04),
        "column.clock": np.asarray(140160),
    }
    receipt = process.validate_terminal(fields, 140160, "living")
    proof = b.rain_memory(memory, "living")
    assert receipt["elements"] == proof["elements"] == 60
    assert receipt["end"] == proof["sha"]
    assert receipt["rain_sha"] == proof["rain_sha"]
    assert receipt["rain_elements"] == proof["rain_elements"] == 12
