"""Discard-only trials. Uses the same Runner, loss, optimizer and restart as the future pilot."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from ..d17 import workflow
from ..d17.split import require
from . import plan, spec, stream, validation
from . import state as fs

PARTS = ["inherited", "hidden", "water", "humidity"]


def one(runner, db, key, opt, carry=None, prev=None):
    t = perf_counter()
    examples, row = workflow.read_batch(db, key)
    row["wait_s"] = row["read_s"]
    runner.carry = carry
    proposed, live = stream.attempt(runner, opt, examples, row, prev, 0 if prev is None else len(key), 0)
    row["wall_s"] = perf_counter() - t
    require(row["effective"] == len(key) and not row["failed"], "trial isolation")
    print("trial", row["step"], row["loss"], row["gradient"], row["grad_parts"], row["compute_s"], flush=True)
    return proposed, live, row, examples


def adam_check(runner, proposal, g):
    x = np.asarray(runner.initial.weights)
    c = g / max(1.0, np.linalg.norm(g))
    m = 0.1 * c
    v = 0.001 * c**2
    rates = spec.rates(1)
    lr = np.where(np.asarray(runner.new), rates[1], rates[0])
    expected = x - lr * ((m / (1.0 - 0.9)) / (np.sqrt(v / (1.0 - 0.999)) + 1e-8) + np.asarray(runner.decay) * x)
    gaps = []
    for actual, host in zip(proposal[:3], (expected, m, v), strict=True):
        np.testing.assert_allclose(actual, host, rtol=1e-9, atol=1e-12)
        gaps.append(float(np.abs(np.asarray(actual) - host).max()))
    return gaps


def group_vjp(runner, examples, row, proposed):
    """One fixed forward trajectory. VJPs are unit-cotangent diagnostics, not extra fits."""
    runner.carry = None
    (batch, mask, origin, _), _ = runner.transfer(list(enumerate(examples)))
    total = np.zeros(spec.WIDTH)
    parts = []
    for i, w in enumerate(np.eye(5)):
        t = perf_counter()
        err, stats, g, *_ = jax.block_until_ready(
            runner.exe(runner.initial, runner.norm, batch, mask, jnp.array(spec.rates(1)), jnp.asarray(w), origin)
        )
        err.throw()
        require(np.isfinite(np.asarray(g)).all(), "nonfinite subgroup gradient")
        np.testing.assert_array_equal(stats["components"], row["components"])
        np.testing.assert_allclose(stats["loss"], np.mean(np.asarray(row["components"])[:, i]), rtol=1.0e-10)
        part = np.asarray(stats["grad_parts"])
        require(np.isfinite(part).all() and part[1] == 0, "partial VJP")
        parts.append(
            dict(
                group=spec.LOSS["groups"][i], loss=float(stats["loss"]), norms=part.tolist(), seconds=perf_counter() - t
            )
        )
        total += 0.2 * np.asarray(g)
        print("probe", i, parts[-1], flush=True)
    norm = float(np.linalg.norm(total))
    np.testing.assert_allclose(row["gradient"], norm, rtol=1e-9, atol=1e-12)
    return dict(parts=PARTS, groups=parts, superposition_norm=norm, adam_gap=adam_check(runner, proposed, total))


def test_resume(home, db, runner, binding):
    keys = plan.order(1, binding["smoke"])
    with TemporaryDirectory(dir=home, prefix="discard-") as tmp:
        loc = Path(tmp)
        p1, end1, r1, examples = one(runner, db, keys[0], runner.initial)
        require(r1["grad_parts"][1] == 0.0 and min(r1["grad_parts"][2:]) > 0.0, "first correction gradients")
        meta = fs.save(loc, binding, 1, [r1], p1, end1)
        p2, end2, r2, _ = one(runner, db, keys[1], p1, end1, r1)
        require(min(r2["grad_parts"]) > 0.0, "second correction gradients")
        resumed, carry, rec, check = fs.restore(loc, binding)
        require(
            meta == check and fs.digest(carry) == fs.digest(end1) and fs.stamp(resumed) == fs.stamp(p1),
            "restart step one",
        )
        actual, tail, rows, m2 = stream.execute(db, runner, loc, binding, 1, resumed, carry, rec["rows"], stop=2)
        require(
            fs.stamp(actual) == fs.stamp(p2) and fs.digest(tail) == fs.digest(end2),
            "next step exact optimizer + column",
        )
        for k, v in r2.items():
            if not k.endswith("_s"):
                require(rows[-1][k] == v, "restart drift " + k)
        print("resume exact", m2["optimizer"], m2["carry"], flush=True)
        groups = group_vjp(runner, examples, r1, p1)
    return dict(
        rows=rows,
        build=runner.build,
        optimizer_exact=True,
        column_exact=True,
        meta=[meta, m2],
        group_probe=groups,
        scope="discard",
        published=0,
    )


def forecast_case(db, runner):
    case = spec.CASES[0]
    forecast = validation.Forecast(runner.norm, 1)
    result = validation.assess(db, forecast, runner.unpack(runner.initial.weights), case)
    r = result["rows"][case]
    require(r["passed"] and r["complete_years"] == 50 and len(r["receipts"]) == 10, "50-year pilot")
    print("forecast", case, r["predicted"][-1], "strict", result["strict"], "ledger", r["peak"], flush=True)
    return dict(case=case, results=result, published=0)


def gpu_trial(db, runner):
    require(runner.size == 32 and "V100" in jax.devices()[0].device_kind, "real GPU")
    block = plan.order(1)[0]
    t = perf_counter()
    first, end, row, ex = one(runner, db, block, runner.initial)
    cold = perf_counter() - t
    runner.carry = None
    trial, io = runner.transfer(list(enumerate(ex)))
    after, rep = runner.run(runner.initial, trial, 32, spec.rates(1))
    require(rep["accepted"] and row["grad_parts"][1] == 0 and min(row["grad_parts"][2:]) > 0, "device step")
    np.testing.assert_allclose(rep["components"], row["components"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(rep["grad_parts"], row["grad_parts"], rtol=1e-8, atol=1e-10)
    for a, b in zip(jax.tree.leaves((first, end)), jax.tree.leaves((after, runner.end)), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)
    stats = jax.devices()[0].memory_stats() or {}
    return dict(
        row=row,
        cold_s=cold,
        build=runner.build,
        warm=rep,
        io=io,
        peak_bytes=stats.get("peak_bytes_in_use"),
        published=0,
    )
