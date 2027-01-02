"""Discard-only trials. Uses the same Runner, loss, optimizer and restart as the future pilot."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from ..d17 import workflow
from ..d17.split import require, sha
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


def check_paired(row):
    """Both CPU and the future padded V100 check start from E0, before any fit step."""
    raw = Path(__file__).with_name("probe.json").read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == "6e5efd5d72dd92779d701abbd9cad743aaf606f4417b4771b4203efd42b95ef1", "CPU preflight fingerprint")
    cpu = json.loads(raw)
    require(
        cpu["design"] == spec.PIN
        and row["attempted"] == cpu["attempted"]
        and [t["receipt"] for t in row["teacher"]] == cpu["receipts"],
        "device pair inputs",
    )
    require(
        row["grad_parts"][1] == 0.0 and min(row["grad_parts"][2:]) > 0.0 and row["events"] == cpu["events"],
        "device switches or gradient support",
    )
    gaps = {}
    for key in ("components", "loss", "prediction", "gradient", "grad_parts", "step_l2"):
        g = np.asarray(row[key])
        ref = np.asarray(cpu[key])
        require(g.shape == ref.shape and np.isfinite(g).all(), "device shape or finite")
        gaps[key] = float(abs(g - ref).max())
        if key in ("gradient", "grad_parts", "step_l2"):
            np.testing.assert_allclose(g, ref, rtol=1e-4, atol=1e-8)
        elif key == "prediction":
            np.testing.assert_allclose(g, ref, rtol=0, atol=1e-6)
        else:
            np.testing.assert_allclose(g, ref, rtol=1e-5, atol=1e-8)
    return dict(against=cpu["source_sha256"], gaps=gaps)


def gpu_trial(db, runner):
    require(runner.size == 32 and "V100" in jax.devices()[0].device_kind, "real GPU")
    t = perf_counter()
    # Compile B32 once, first with two active lanes for the matched CPU comparison.
    # Publish no state. Use a full 32-station batch for both synchronized throughput calls.
    _, _, small, _ = one(runner, db, [(s, 1961) for s in spec.CASES], runner.initial)
    paired = check_paired(small)
    paired.update(seconds=perf_counter() - t, row=small)
    print("V100 vs CPU", paired["gaps"], flush=True)
    del _
    runner.checked = False
    runner.end = runner.carry = None
    block = plan.order(1)[0]
    t = perf_counter()
    first, end, row, ex = one(runner, db, block, runner.initial)
    loaded = perf_counter() - t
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
        paired=paired,
        loaded_s=loaded,
        build=runner.build,
        warm=rep,
        io=io,
        peak_bytes=stats.get("peak_bytes_in_use"),
        published=0,
    )


def verify(db, runner, archive, home):
    """Pre-submit reader coverage and shape checks, no simulation, gradient or weight update."""
    from ..d17 import split, train
    from . import campaign, selection, update

    require(runner.size == plan.BATCH and callable(campaign.run), "real entry")
    keys = plan.order(1)[-10]
    examples, row = workflow.read_batch(db, keys)
    require(row["supported"] == list(map(list, keys)) and len(examples) == 23, "tail assigned")
    batch, mask, truth, own = stream.pack(list(enumerate(examples)), None, 32)
    np.testing.assert_array_equal(mask, np.arange(32) < 23)
    np.testing.assert_array_equal(truth, 0.0)
    np.testing.assert_array_equal(own, 0.0)
    for x in jax.tree.leaves(batch):
        np.testing.assert_array_equal(x[23:], np.repeat(x[22:23], 9, axis=0))

    def shape(b):
        return update.run(
            runner.unpack,
            runner.new,
            runner.decay,
            runner.initial,
            runner.norm,
            b,
            mask,
            jnp.array(spec.rates(1)),
            jnp.full(5, 0.2),
            truth,
        )

    # Abstract shapes only. Do not compile or execute a B32 training pass on free CPUs.
    _, report, g, _, _, opt, _ = jax.eval_shape(shape, batch)
    require(
        report["components"].shape == (32, 5)
        and report["subterms"].shape == (32, 26)
        and opt.weights.shape == g.shape == (spec.WIDTH,),
        "training shape",
    )
    del examples, batch
    scoring = validation.Validation()
    site = split.groups()["validation"][0]
    require(site not in db.stations and len(scoring.stations) == 67, "validation assignment")
    anchor = None
    receipts = []
    for i, year in enumerate((1961, 1966)):
        start, _, _, annual, receipt, stamp = validation.pair(scoring, site, year)
        if i == 0:
            anchor = stamp
        require(stamp == anchor and (start is not None) == (i == 0), "scoring origin")
        np.testing.assert_array_equal(annual, archive["rows"][site]["reference"][5 * i : 5 * i + 5])
        receipts.append(receipt)
    base = selection.baseline(archive)
    # r82 completed the old-loss VJP and wrote a signed JSON, then rejected tuple -> list
    # on receipt readback. Verify its actual bytes and corrected key serializer here.
    saved = train.recover(home.parent / "r82-parity/parity.json")
    require(
        saved["keys"] == list(map(list, [(s, 1961) for s in spec.CASES]))
        and saved["design"] == spec.PIN
        and saved["gaps"]["weight"] < 1e-9
        and saved["gaps"]["loss"] == 0,
        "signed parity",
    )
    train.sealed(home / "parity-readback.json", saved)
    require(
        (home / "parity-readback.json").read_bytes() == (home.parent / "r82-parity/parity.json").read_bytes(),
        "parity bytes",
    )
    return dict(
        tail=row["attempted"],
        receipts=row["teacher"],
        mask=mask.tolist(),
        read_s=row["read_s"],
        components=list(report["components"].shape),
        width=g.shape[0],
        validation_receipts=receipts,
        validation_reader_years=10,
        validation_forecasts=0,
        parent_score=base["score"],
        parity=saved["gaps"],
        published=0,
    )
