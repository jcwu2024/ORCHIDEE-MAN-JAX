"""Synthetic guards for readback, without touching model inputs, site archives or JAX."""

import hashlib
import io
from pathlib import Path

import numpy as np
import pytest

from research.compact_physics.global_validation import domain_readback as audit


def test_packet_requires_fingerprint_and_finite_data(tmp_path):
    buf = io.BytesIO()
    np.savez(buf, observation=np.array([np.nan]))
    payload = buf.getvalue()
    archive = Path("small.npz")
    (tmp_path / archive).write_bytes(payload)
    records = audit.Records(tmp_path)
    with pytest.raises(ValueError, match="small.npz"):
        records.packet(archive, "0" * 64)
    assert not records.pins
    with pytest.raises(ValueError, match="small.npz"):
        records.packet(archive, hashlib.sha256(payload).hexdigest())


def test_handoff_checks_clock_and_lag_even_when_values_are_close():
    row = dict(clock=np.array([17519, 17520, 17521]))
    for name in ("humrel", "qsurf"):
        row[name] = np.array([0.2, 0.4, 0.5])
        row["exit_" + name] = np.array([0.4, 0.5, 0.3])
    assert audit.handoff(row) == 2
    with pytest.raises(ValueError, match="clocks"):
        audit.handoff(dict(row, clock=np.array([17519, 17520, 17522])))
    for key in ("humrel", "qsurf"):
        broken = row[key].copy()
        broken[-1] = np.nextafter(broken[-1], 1.0)
        with pytest.raises(ValueError, match="lag"):
            audit.handoff({**row, key: broken})


def test_daily_zeros_are_exact_and_absolute_gate_is_inclusive():
    ref = np.zeros((1, 10))
    a = ref.copy()
    a[0, 2] = 1e-8
    assert audit.days(ref, a, 1)["peak"] == 1e-8
    for i, v in ((0, 1e-16), (3, np.nan), (4, np.nextafter(1e-8, 1.0))):
        b = a.copy()
        b[0, i] = v
        with pytest.raises(ValueError):
            audit.days(ref, b, 1)


def test_strict_state_tolerance_is_elementwise_against_reference():
    ref = {"x": np.array([0.0, 1000.0])}
    test = {"x": np.array([1.0e-8, 1000.0 + 1.0e-7])}
    prior = dict(absolute={"x": float((test["x"] - ref["x"]).max())}, samples=2, beyond=0)
    assert audit.compare(ref, test, ["x"], prior)["x"]["scaled"] == 1
    test["x"][0] = np.nextafter(1e-8, 1.0)
    with pytest.raises(ValueError, match="window mismatch"):
        audit.compare(ref, test, ["x"], prior)


def test_cold_surface_thermal_phase_and_water_ice_are_distinct():
    day = dict(min_soil_K="274.15", thermal_steps="1", hydro_steps="0", surface_steps="1", max_soil="7e-9", neg="0")
    summary = audit.margins([day])
    assert summary["surface"] == summary["thermal"] == 1
    assert summary["hydro"] == summary["both"] == 0
    for bad in (dict(min_soil_K="273.15"), dict(max_soil="1e-8"), dict(thermal_steps="0")):
        with pytest.raises(ValueError):
            audit.margins([{**day, **bad}])
