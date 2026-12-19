"""Independent strict ledger forecast, conserved water, continuation and adapter."""

import json
from types import SimpleNamespace
from typing import NamedTuple

import jax
import numpy as np
import pytest
from jax.experimental import checkify
from test_monthly_flux_run import ledger as flux_fields
from test_monthly_flux_run import state as flux_state

from research.monthly_coarse_graining import compact_package as package
from research.monthly_coarse_graining import (
    flux_run,
    ledger_assess,
    ledger_decoder,
    ledger_fit,
    ledger_model,
    ledger_run,
)
from research.monthly_coarse_graining.compact_driver import Days
from research.monthly_coarse_graining.delivery_capture import sha


def water_fields():
    fields, canopy_initial, canopy_final, days = flux_fields()
    site = SimpleNamespace(water=SimpleNamespace(dz=np.r_[0.0, np.full(10, 200.0)]), heat=SimpleNamespace(njsc=np.array([2])))
    initial = ledger_model.State(canopy_initial, np.asarray(114.03), np.asarray(-0.01))
    ae = np.array([-0.01, 0.02, 0.05])
    uptake = np.array([0.0, -0.03, 0.25])
    runoff = np.array([0.01, 0.0, 0.01])
    drain = np.array([0.02, 0.03, 0.10])
    soil = initial.soil_mm + np.cumsum(fields["ground"] - ae - uptake - runoff - drain)
    fields.update(soil_mm=soil, soil_ae=ae, uptake=uptake, runoff=runoff, drainage=drain, water_residual=np.zeros(3))
    final = ledger_model.State(canopy_final, soil[-1], np.asarray(-0.002))
    return fields, initial, final, site, days


def test_signed_soil_and_total_water_audits_and_mcr_diagnostic():
    with jax.enable_x64():
        fields, initial, final, site, days = water_fields()
        result = ledger_run.audit(fields, initial, final, site, days)
        assert all(v < 1e-12 for v in result["closure"].values())
        assert result["mineral"]["uniform_mcr_mm"] == pytest.approx(114.0)
        assert result["mineral"]["below_mcr_days"] == 1
        assert result["mineral"]["below_mcr"][0]["clock"] == 144
        assert result["mineral"]["below_mcr"][0]["deficit_mm"] == pytest.approx(0.09)
        assert result["mineral"]["final_ae_mm"] == -0.002
        assert result["mineral"]["final_mm"] == final.soil_mm
        assert result["water"]["soil_ae"]["negative"] == -0.01
        assert result["water"]["uptake"]["negative"] == -0.03
        assert abs(result["mineral"]["cumulative_water_residual_mm"]) < 1e-12
        assert abs(result["mineral"]["cumulative_soil_residual_mm"]) < 1e-12

        bad_soil = fields["soil_mm"].copy()
        bad_soil[1] += 1e-5
        with pytest.raises(ValueError, match="water closure"):
            ledger_run.audit(dict(fields, soil_mm=bad_soil), initial, final, site, days)
        bad_soil[1] = -0.001
        with pytest.raises(ValueError, match="soil water domain"):
            ledger_run.audit(dict(fields, soil_mm=bad_soil), initial, final, site, days)
        bad_soil[1] = 10000.0
        with pytest.raises(ValueError, match="soil water domain"):
            ledger_run.audit(dict(fields, soil_mm=bad_soil), initial, final, site, days)
        with pytest.raises(ValueError, match="negative release"):
            ledger_run.audit(dict(fields, runoff=np.array([-0.01, 0.0, 0.01])), initial, final, site, days)
        with pytest.raises(ValueError, match="water closure"):
            ledger_run.audit(dict(fields, water_residual=np.array([0.0, -1e-5, 0.0])), initial, final, site, days)
        with pytest.raises(AssertionError):
            ledger_run.audit(fields, initial, final._replace(soil_mm=final.soil_mm + 1.0), site, days)
        with pytest.raises(FloatingPointError, match="nonfinite final state"):
            ledger_run.audit(fields, initial, final._replace(ae=np.asarray(np.nan)), site, days)


def test_nested_numeric_restart_keeps_ledger_state(tmp_path):
    with jax.enable_x64():
        initial = ledger_model.State(flux_state(), np.asarray(112.2), np.asarray(-0.12))
        final = ledger_model.State(flux_state(96), np.asarray(117.5), np.asarray(-0.02))
        fields = package.flatten(dict(column=final))
        digest = package.save_npz(tmp_path / "final.npz", fields)
        daily = package.save_npz(tmp_path / "daily.npz", {"clock": np.array([48, 96])})
        contract = {"mode": "ledger", "case": "a", "weights": "b"}
        fit_raw = b'{"completed": 5}'
        (tmp_path / "fit-run.json").write_bytes(fit_raw)
        meta = dict(format=1, contract=contract, offset=0, days=2, initial_clock=0, last_clock=96, daily=daily,
                    final=digest, fit={"report": sha(fit_raw)}, fit_snapshot=sha(fit_raw))
        report = tmp_path / "run.json"
        report.write_text(json.dumps(meta))
        restored, offset, previous = flux_run.continuation(initial, tmp_path, contract, 0)
        assert offset == 2 and previous == sha(report.read_bytes())
        jax.tree.map(np.testing.assert_array_equal, restored, final)
        fields.pop("column.ae")
        (tmp_path / "final.npz").unlink()
        meta["final"] = package.save_npz(tmp_path / "final.npz", fields)
        report.write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="restart schema"):
            flux_run.continuation(initial, tmp_path, contract, 0)


class Canopy(NamedTuple):
    clock: object
    memory: object


def test_strict_scan_keeps_state_and_compilation_cache(monkeypatch):
    def scan(site, initial, params, days, p, norm):
        def update(state, item):
            met, clock = item
            checkify.check(state.clock + 48 == clock, "source clock")
            ae = state.ae + met[0, 0] * params
            soil = state.soil_mm + site - ae + p * norm
            checkify.check(soil >= 0.0, "soil water deficit")
            new = ledger_model.State(Canopy(clock, state.canopy.memory + soil), soil, ae)
            return new, new

        return jax.lax.scan(update, initial, (days.met, days.end_clock))

    def forbid(*_):
        pytest.fail("forecast must use strict public scan")

    monkeypatch.setattr(ledger_model, "scan", scan)
    monkeypatch.setattr(ledger_model, "encode", lambda p, norm, days: days)
    monkeypatch.setattr(ledger_model, "loss_trace", forbid)
    with jax.enable_x64():
        n = 5
        days = Days(None, np.ones((n, 48, 13)), np.arange(n) == 0, 48 * np.arange(1, n + 1))
        initial = ledger_model.State(Canopy(np.asarray(0), np.asarray(1.0)), np.asarray(5.0), np.asarray(0.0))
        args = jax.device_put((np.asarray(0.5), initial, np.asarray(0.1), days, np.asarray(1.0), np.asarray(0.5)))
        cache = {}
        chunked, timing = ledger_run.simulate(args, 2, cache)
        whole, _ = ledger_run.simulate(args, 5, {})
        jax.tree.map(np.testing.assert_array_equal, chunked, whole)
        assert timing["segments"] == 3 and len(cache) == 2
        changed = (*args[:2], jax.device_put(np.asarray(0.2)), *args[3:])
        rerun, timing = ledger_run.simulate(changed, 2, cache)
        assert timing["builds"] == {} and len(cache) == 2
        assert rerun[0].soil_mm < chunked[0].soil_mm
        invalid = (*args[:2], jax.device_put(np.asarray(10.0)), *args[3:])
        with pytest.raises(checkify.JaxRuntimeError, match="soil water deficit"):
            ledger_run.simulate(invalid, 2, cache)


def test_checkpoint_report_snapshot_source_lock_and_shared_adapter(tmp_path, monkeypatch):
    fit = tmp_path / "run.json"
    checkpoint = tmp_path / "w5.npz"
    checkpoint.write_bytes(b"synthetic packet")
    meta = dict(kind="column_joint", roster={"group": "train"}, completed=5, experiment={"feedback": True}, network={},
                source=ledger_run.scripts(ledger_fit.SOURCES), checkpoints={"5": {"file": checkpoint.name, "sha": sha(checkpoint.read_bytes())}})
    meta["contract"] = {k: meta[k] for k in ("kind", "roster", "source", "network", "experiment")}
    fit.write_text(json.dumps(meta))
    original = fit.read_bytes()

    def restore(path, digest, config):
        assert path != checkpoint and path.read_bytes() == checkpoint.read_bytes()
        assert digest == sha(path.read_bytes()) and config == meta["network"]
        assert not (path.parent / "complete.json").exists()
        fit.write_text(json.dumps(dict(meta, completed=10)))
        return np.ones(2), np.zeros(1)

    monkeypatch.setattr(ledger_decoder, "restore", restore)
    old = ledger_run.load_weights(tmp_path, 5)
    assert old.report == original and old.receipt["report"] == sha(original)
    advanced = ledger_run.load_weights(tmp_path, 5)
    assert old.lineage == advanced.lineage and old.receipt["report"] != advanced.receipt["report"]
    backend = ledger_assess.Ledger(tmp_path, advanced.receipt)
    assert backend.name == "ledger" and set(ledger_fit.SOURCES) <= set(backend.sources)
    monkeypatch.setattr(ledger_model, "begin", lambda site, p, column: column)
    monkeypatch.setattr(ledger_run, "simulate", lambda args, block, cache: ((args[1], Canopy(np.array([48]), np.zeros(1))), {}))

    def reject(*_):
        raise ValueError("water closure")

    monkeypatch.setattr(ledger_run, "audit", reject)
    case = SimpleNamespace(site=np.asarray(1.0), state=np.asarray(2.0), days=np.ones(2))
    with pytest.raises(FloatingPointError, match="water closure"):
        backend(case, np.ones(4))
    fit.write_text(json.dumps(dict(meta, source={})))
    with pytest.raises(ValueError, match="column model provenance"):
        ledger_run.load_weights(tmp_path, 5)
