"""Lossless, short-window reader for full-JAX half-hours and physical ledgers.

This does not write to the D5/D6 cache or mint a release receipt. The
conditional and joint cold paths require a real clock-zero seed. A later
window is read as a continuation with no establishment.
"""

import jax
import numpy as np

from research.monthly_coarse_graining import bridge_cold_audit as audit
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import hybrid_run
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_filters as codec
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

DAWN = ("lai", "veget", "vcmax", "temp_growth", "inundation")
PROFILE = ("shumdiag", "stempdiag")
INLET = ("humrel", "qsurf")


def shape(k, n):
    if k in (*INLET, "growth"):
        return (n, 48)
    if k in PROFILE:
        return (n, 48, 11)
    if k in ("moisture", "roots"):
        return (n, 11)
    return (n, 6) if k == "obs" else (n,)


def assemble(trace, daily, column):
    """Select values by their source time. Never infer growth from transpiration."""
    n = len(daily)
    before = int(column.clock)
    verify(n > 0 and before % 48 == 0 and daily.shape == (n, 10) and daily.dtype == np.float64, "ledger axes")
    np.testing.assert_array_equal(trace["clock"], before + np.arange(1, n * 48 + 1))
    verify(all(len(v) == 48 * n and np.isfinite(v).all() for v in trace.values()), "incomplete native trace")

    def matrix(k):
        a = trace[k]
        return a.reshape((n, 48, *a.shape[1:]))

    fields = dict(obs=daily[:, :6])
    for k in INLET:
        src = trace[k]
        dst = trace["exit_" + k]
        np.testing.assert_array_equal(src[0], getattr(column.fast, k), err_msg=k)
        np.testing.assert_array_equal(src[1:], dst[:-1], err_msg=k)
        fields[k] = matrix(k)
        fields["next_" + k] = matrix("exit_" + k)[:, -1]
    for k in DAWN:
        day = matrix(k)
        np.testing.assert_array_equal(day, np.broadcast_to(day[:, :1], day.shape), err_msg=k)
        fields[k] = day[:, 0]
        v = column.inundation if k == "inundation" else getattr(column.plant, k)
        np.testing.assert_allclose(fields[k][0], v, atol=1e-12, rtol=0, err_msg=k)
    for k in ("growth", *PROFILE):
        fields[k] = matrix(k)
    for k in ("moisture", "roots"):
        fields[k] = matrix(k)[:, -1]
    verify(
        set(fields) == set(cache.TARGETS)
        and all(v.dtype == np.float64 and v.shape == shape(k, n) for k, v in fields.items()),
        "target schema",
    )
    np.testing.assert_allclose(matrix("gpp").sum(1), daily[:, 0], atol=1e-13, rtol=1e-13)
    np.testing.assert_array_equal(daily[int(before == 0) :, 7], 0.0)
    if before == 0:
        verify(daily[0, 7] > 0 and np.all(column.plant.carbon == 0), "one establishment")
    closure = hybrid_run.audit(daily, float(column.plant.carbon[:12].sum()))
    return fields, closure


def warm_start(start, first, previous):
    """Project the native day-one *end* for training readout only. No seed or new annual reset."""
    raw = audit.packet_fields(first)
    raw["column.plant.firstcall_season"] = np.asarray(False)
    fraction = 1 - float(previous.fields_by_component["slowproc_stomate_previous_step_state"]["veget"][0, 13])
    verify(1e-8 < fraction <= 1, "day-one bare fraction")
    # The driver packet saves grid AE while a training column carries tile AE.
    raw["column.fast.soil.ae"] = np.asarray(raw["column.fast.soil.ae"] / fraction)
    column = pkg.rebuild(raw)["column"]
    verify(int(column.clock) == 17568, "January 1962 continuation")
    return dict(start, column=column, seed=None), fraction


def check_example(example, fields, trace):
    sample = example.sample
    np.testing.assert_array_equal(example.obs, fields["obs"])
    for k in INLET:
        np.testing.assert_array_equal(getattr(sample.target, k).ravel(), trace["exit_" + k])
    for k in ("growth", *PROFILE):
        np.testing.assert_array_equal(getattr(sample.target, k), fields[k])
    for k in ("moisture", "roots"):
        np.testing.assert_array_equal(getattr(sample, k), fields[k])
    verify(all(np.isfinite(a).all() for a in jax.tree.leaves(sample)), "nonfinite batch")


def readout(folder, start, days, trace, daily, record):
    fields, ledger = assemble(trace, daily, start["column"])
    n = len(daily)
    np.testing.assert_array_equal(days.end_clock, trace["clock"][47::48])
    cold = int(start["column"].clock) == 0
    verify(cold == (start["seed"] is not None) and bool(days.new_year[0]) == cold, "training origin")
    if cold:
        np.testing.assert_allclose(daily[0, 7], start["seed"][:12].sum(), rtol=0, atol=1e-12)
    pin = cache.write_fields(folder / "targets.npz", fields, codec.FORMAT)
    restored = cache.read_fields(folder / "targets.npz", pin, codec.FORMAT)
    verify(control.delta(fields, restored)["bits_different"] == 0, "lossless target filter")
    reader = cache.example(start, days, restored, start["params"])
    direct = cache.example(start, days, fields, start["params"])
    check_example(reader, fields, trace)
    if cold:
        batch = cache.compare_batch(reader, direct)
    else:
        batch = {}
        for mode in ("conditional", "joint"):
            a, b = reader.item(mode), direct.item(mode)
            verify(jax.tree.structure(a) == jax.tree.structure(b), "continuation structure")
            for v, w in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
                np.testing.assert_array_equal(v, w, strict=True)
            batch[mode] = dict(fields=len(jax.tree.leaves(a)), values=sum(np.size(v) for v in jax.tree.leaves(a)))
    record.update(
        targets=pin,
        format=codec.FORMAT,
        fields={k: list(v.shape) for k, v in fields.items()},
        clock=[int(trace["clock"][0]), int(trace["clock"][-1])],
        days=n,
        ledger=ledger,
        cold=cold,
        reader="multisoil_net.item" if cold else "Example.item",
        batch=batch,
        journal=store.saved(folder / "journal.npz", dict(daily=daily, **trace)),
    )
    return fields
