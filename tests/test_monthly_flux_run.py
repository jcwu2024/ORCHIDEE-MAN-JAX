"""Independent flux runner: carried state, receipts, signed ledgers and sharing."""

import json
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify
from test_monthly_compact_carbon import sample

from research.monthly_coarse_graining import compact_package as package
from research.monthly_coarse_graining import flux_assess, flux_boundary, flux_model, flux_run
from research.monthly_coarse_graining.compact_driver import Days
from research.monthly_coarse_graining.compact_surface import CompactSurfaceState
from research.monthly_coarse_graining.delivery_capture import sha


def state(clock=0):
    surface = CompactSurfaceState(
        np.array([[0.14, 0.2]]), np.array([0.96]), np.array([0.2]), np.array([0.03]),
        np.array([3.2]), np.array([[0.0, 3.2]]), np.zeros(1), np.zeros((1, 1)),
    )
    return flux_model.State(
        sample()[0], np.arange(7.0), np.asarray(0.2), np.asarray(0.016), np.asarray(0.7), np.asarray(clock),
        surface, np.asarray(298.0), np.asarray(0.02), np.asarray(25.0), np.asarray(0.4), np.array([0.1, -0.02, 0.3, -0.1]),
    )


def test_full_numeric_continuation_preserves_feedback_and_surface(tmp_path):
    with jax.enable_x64():
        initial = state()
        final = state(96)._replace(memory=np.arange(7.0) + 0.31, temperature=np.asarray(300.0), store=np.asarray(-0.002),
                                   previous=np.array([-0.1, 0.2, -0.3, 0.4]))
        receipt = package.save_npz(tmp_path / "final.npz", package.flatten(dict(column=final)))
        daily = package.save_npz(tmp_path / "daily.npz", {"clock": np.array([48, 96])})
        contract = dict(case="A", weights="B", mode="flux", source={"flux_model": "C"})
        fit_report = b'{"completed": 5}'
        (tmp_path / "fit-run.json").write_bytes(fit_report)
        meta = dict(format=1, contract=contract, offset=0, days=2, initial_clock=0, last_clock=96, daily=daily, final=receipt,
                    fit={"report": sha(fit_report)}, fit_snapshot=sha(fit_report))
        report = tmp_path / "run.json"
        report.write_text(json.dumps(meta))
        restored, offset, previous = flux_run.continuation(initial, tmp_path, contract, 0)
        assert offset == 2 and previous == sha(report.read_bytes())
        jax.tree.map(np.testing.assert_array_equal, restored, final)
        with pytest.raises(ValueError, match="incompatible continuation"):
            flux_run.continuation(initial, tmp_path, dict(contract, weights="changed"), 0)
        report.write_text(json.dumps(dict(meta, initial_clock=48)))
        with pytest.raises(ValueError, match="restart initial clock"):
            flux_run.continuation(initial, tmp_path, contract, 0)
        report.write_text(json.dumps(dict(meta, daily="bad")))
        with pytest.raises(ValueError):
            flux_run.continuation(initial, tmp_path, contract, 0)


def ledger():
    initial = state()
    obs = np.array([[-0.2, -0.5, 10.0, 2.0, 0.3, 0.0], [0.0, -0.1, 10.0, 2.0, 0.1, 0.0],
                    [1.5, 0.8, 10.0, 2.0, 0.5, 0.2]])
    live = float(np.sum(initial.plant.carbon[:12])) + np.cumsum(obs[:, 1])
    rain = np.array([0.1, 0.0, 0.3])
    wet, ground = np.array([-0.01, 0.04, 0.02]), np.array([0.08, -0.02, 0.27])
    soil_store = initial.store + np.cumsum(rain - wet - ground)
    transpir, bare = np.array([0.0, -0.2, 0.3]), np.array([-0.05, 0.0, 0.15])
    end_carbon = np.asarray(initial.plant.carbon).copy()
    end_carbon[0] += obs[:, 1].sum()
    final = initial._replace(
        plant=initial.plant._replace(carbon=end_carbon), clock=np.asarray(144), store=np.asarray(soil_store[-1]),
        temperature=np.asarray(298.0), previous=np.array([transpir[-1], wet[-1], bare[-1], ground[-1]]),
    )
    fields = dict(
        obs=obs, clock=np.arange(1, 4) * 48, min_q=np.full(3, 0.01), min_soil=np.full(3, 291.0),
        active=np.array([20, 0, 10]), min_surface=np.full(3, 295.0), rain=rain, wet=wet, ground=ground,
        store=soil_store, transpir=transpir, bare=bare, canopy_balance=np.zeros(3),
    )
    for i, k in enumerate(("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")):
        fields["carbon." + k] = obs[:, i].copy()
    fields.update({"carbon.valid": np.ones(3, bool), "carbon.live_carbon": live, "carbon.death": np.zeros(3),
                   "carbon.turnover": np.zeros(3), "carbon.negative_half_hours": np.array([2, 0, 1])})
    days = SimpleNamespace(end_clock=fields["clock"], air=SimpleNamespace(precip_rain=np.repeat(rain[:, None] / 48, 48, axis=1)))
    return fields, initial, final, days


def test_independent_canopy_balance_and_signed_diagnostics():
    with jax.enable_x64():
        fields, initial, final, days = ledger()
        audit = flux_run.audit(fields, initial, final, days)
        assert audit["closure"]["canopy_mm"] < 1e-14
        assert audit["closure"]["canopy_step_mm"] == 0
        assert audit["negative_gpp_days"] == 1 and audit["negative_gpp_half_hours"] == 3
        assert audit["water"]["transpir"]["negative"] == -0.2
        assert audit["water"]["transpir"]["positive"] == 0.3
        assert audit["water"]["ground"]["negative_days"] == 1
        assert audit["water"]["wet"]["negative"] == -0.01
        bad = dict(fields, store=fields["store"].copy())
        bad["store"][1] += 1e-6
        with pytest.raises(ValueError, match="canopy closure"):
            flux_run.audit(bad, initial, final, days)
        with pytest.raises(ValueError, match="canopy closure"):
            flux_run.audit(dict(fields, canopy_balance=np.array([0.0, 1e-5, 0.0])), initial, final, days)
        with pytest.raises(FloatingPointError, match="nonfinite daily fields"):
            flux_run.audit(dict(fields, wet=np.array([0.0, np.nan, 0.0])), initial, final, days)
        with pytest.raises(AssertionError):
            flux_run.audit(fields, initial, final._replace(previous=np.zeros(4)), days)


class Toy(NamedTuple):
    clock: object
    memory: object


def test_block_scan_keeps_memory_and_caches_only_schema(monkeypatch):
    def block(site, old, params, days, p, norm):
        def update(state, item):
            met, clock = item
            checkify.check(state.clock + 48 == clock, "source clock")
            memory = state.memory + params * met[0, 0] + site + p * norm
            new = Toy(clock, memory)
            return new, new

        return jax.lax.scan(update, old, (days.met, days.end_clock))

    monkeypatch.setattr(flux_run, "block", block)
    with jax.enable_x64():
        n = 5
        days = Days(None, np.ones((n, 48, 13)), np.array([True, False, False, False, False]), 48 * np.arange(1, n + 1))
        values = jax.device_put((np.asarray(1.0), Toy(np.asarray(0), np.asarray(2.0)), np.asarray(3.0), days,
                                 np.asarray(4.0), np.asarray(5.0)))
        cache = {}
        chunked, timing = flux_run.simulate(values, 2, cache)
        whole, _ = flux_run.simulate(values, 5, {})
        jax.tree.map(np.testing.assert_array_equal, chunked, whole)
        assert timing["segments"] == 3 and len(cache) == 2
        changed = (*values[:2], jax.device_put(np.asarray(4.0)), *values[3:])
        rerun, build = flux_run.simulate(changed, 2, cache)
        assert build["builds"] == {} and len(cache) == 2
        np.testing.assert_allclose(rerun[0].memory - chunked[0].memory, 5.0)
        with pytest.raises(FloatingPointError, match="nonfinite state"):
            flux_run.simulate((*values[:4], jnp.asarray(np.nan), values[5]), 2, cache)


def test_flux_weight_lineage_and_shared_failure_adapter(tmp_path, monkeypatch):
    fit = tmp_path / "run.json"
    meta = dict(kind="flux_joint", roster={"group": "train"}, completed=2, experiment={"feedback": True}, network={},
                source=flux_run.scripts(("daily_boundary", "flux_boundary", "flux_day", "flux_model", "canopy_bridge",
                                         "daily_reduced", "negative_gpp", "compact_carbon")),
                checkpoints={"2": {"file": "w2.npz", "sha": "packet"}})
    meta["contract"] = {k: meta[k] for k in ("kind", "roster", "source", "network", "experiment")}
    fit.write_text(json.dumps(meta))
    ck = dict(report=sha(fit.read_bytes()), step=2, weights="packet", network={})
    monkeypatch.setattr(flux_boundary, "restore", lambda *_: (np.ones(2), np.zeros(1)))
    old = flux_run.load_weights(tmp_path, 2)
    assert old.receipt == ck
    backend = flux_assess.Flux(tmp_path, ck)
    assert backend.name == "flux" and "flux_day" in backend.sources and "negative_gpp" in backend.sources
    meta["completed"] = 3
    fit.write_text(json.dumps(meta))
    advanced = flux_run.load_weights(tmp_path, 2)
    assert old.lineage == advanced.lineage and old.receipt["report"] != advanced.receipt["report"]

    monkeypatch.setattr(flux_model, "begin", lambda p, column: column)
    monkeypatch.setattr(flux_run, "simulate", lambda args, block, cache: ((args[1], Toy(np.array([48]), np.array([0.0]))), {}))

    def reject(*_):
        raise ValueError("canopy closure")

    monkeypatch.setattr(flux_run, "audit", reject)
    case = SimpleNamespace(site=np.asarray(1.0), state=np.asarray(2.0), days=np.ones(2))
    with pytest.raises(FloatingPointError, match="canopy closure"):
        backend(case, np.ones(4))
