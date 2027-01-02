"""Discarded two-training-site controls. No fit checkpoint or evaluation-membership changes."""

from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify
from jax.flatten_util import ravel_pytree

from .. import daily_boundary, multisoil_net
from ..d16.exchange import diagnose
from ..d17 import engine, train, workflow
from ..d17 import model as old
from ..d17 import network as old_network
from ..d17.split import require
from ..d18 import candidate, fit_stream, gradient
from . import data, exchange, loss_reference, model, objective, spec, stream, update


def match(x, y, tol=1e-9):
    a, b = jax.device_get((x, y))
    require(jax.tree.structure(a) == jax.tree.structure(b), "tree")
    peak = 0.0
    for u, v in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        require(np.isfinite(u).all() and np.isfinite(v).all(), "comparison not finite")
        if np.asarray(u).dtype.kind in "iub":
            np.testing.assert_array_equal(u, v)
        else:
            np.testing.assert_allclose(u, v, rtol=0, atol=tol)
            peak = max(peak, float(np.max(np.abs(u - v))))
    return peak


def trajectory(p, norm, site, start, params, seed, weather, *, revised):
    old.check_start(site, start, params)
    encoded = old_network.atmosphere(p, norm, weather)

    def step(before, day):
        if revised:
            dawn = old.opening(site, before, day)
            x, detail = exchange.exchange(p, norm, site, dawn, day, trace=True)
            end, r, x = model.finish(site, dawn, day, params, seed, x)
            # Against the unextended final diagnostic for zero residuals.
            error = jnp.stack(
                (
                    jnp.max(jnp.abs(detail["delta"])),
                    jnp.max(jnp.abs(detail["us"].sum(-1) - x.fields.humrel)),
                    jnp.max(jnp.abs(detail["after"][-1] - x.end.roots)),
                    jnp.max(jnp.abs(detail["us"][-1] - x.end.us)),
                    jnp.max(jnp.abs(detail["first"] - detail["mc"])),
                    jnp.max(jnp.abs(detail["mc"] @ site.water.dh - detail["volume"])),
                )
            )
            margin = jnp.min(jnp.abs(detail["margin"][:, 1:]))
        else:
            end, r, x = old.advance(p, norm, site, before, params, seed, day)
            error, margin = jnp.zeros(6), jnp.float64(0)
        inlet = daily_boundary.inlet(x.fields, before.boundary.humrel, before.boundary.qsurf)
        return end, (
            end,
            r,
            x.fields.humrel,
            x.fields.qsurf,
            x.fields.shumdiag,
            x.fields.stempdiag,
            x.flux,
            x.routes,
            inlet.humrel,
            inlet.qsurf,
            error,
            margin,
        )

    return jax.lax.scan(step, start, encoded)


def direction(p, norm, site, dawn, params, seed, day, target):
    """Compare the derivative of a single *untruncated* day along output-matrix directions."""
    hidden, (out, bias) = p["correction"]

    def value(matrix):
        test = dict(p, correction=(hidden, (matrix, bias)))
        x, detail = exchange.exchange(test, norm, site, dawn, day, trace=True)
        end, r, x = model.finish(site, dawn, day, params, seed, x)
        loss, _ = objective.daily(x, r.obs, target, day.air.swdown)
        groups = jnp.stack((loss[:6].sum() / 7, loss[6:17].mean(), loss[17:].mean()))
        active = (
            r.active,
            detail["dew"],
            detail["after"] > 0,
            x.fields.humrel > 1e-8,
            x.end.roots > 0,
            x.fields.shumdiag > 0.0,
            x.fields.shumdiag < 1.0,
            end.plant.lai > 0.01,
        )
        return 0.2 * groups.sum(), (active, r.balance.max())

    (_, (switches, balance)), grad = jax.value_and_grad(value, has_aux=True)(out)

    def one(use_q):
        g = jnp.where((jnp.arange(12) == 11) == use_q, grad, 0.0)
        v = g / jnp.linalg.norm(g)
        ad = jnp.vdot(v, grad)

        def test(h):
            (a, (a1, b1)), (b, (a2, b2)) = value(out + h * v), value(out - h * v)
            changed = sum(
                jnp.sum((left != ref) | (right != ref)) for left, right, ref in zip(a1, a2, switches, strict=True)
            )
            return (a - b) / (2 * h), changed, jnp.maximum(b1, b2)

        return ad, jax.vmap(test)(jnp.asarray([1.0e-6, 2.0e-7]))

    return balance, jax.vmap(one)(jnp.array([False, True]))


def extremes():
    # Exercise exact wilting, newly wet unsupported layers, then all dry.
    roots = jnp.zeros(11).at[1:3].set(0.5)
    wet = -jnp.ones((48, 11))
    wet = wet.at[0].set(0.0).at[1, 1].set(1e-10).at[2, 2:].set(0.2)
    after, us = exchange.supplies(roots, wet, jnp.clip(wet, 0.0, 1.0))
    checkify.check(
        jnp.all(after[0] == roots)
        & jnp.all(after[1:, 1] == 1.0)
        & jnp.all(us[2:] == 0.0)
        & jnp.all(after[:, 3:] == 0.0),
        "dry carry",
    )
    return after[1], us.sum(1).max()


def check_day(p, norm, row, before, idx):
    import time

    day = jax.tree.map(lambda x: x[idx], row.days)
    label = jax.tree.map(lambda x: x[idx], row.target.original)

    def single(p, norm, site, before, params, seed, day, target):
        enc = old_network.atmosphere(p, norm, day)
        dawn = old.opening(site, before, enc)
        out, info = exchange.exchange(p, norm, site, dawn, enc, trace=True)
        raw = multisoil_net.properties(site.heat.njsc)
        roots, us, h, _, _ = diagnose(site.water.dz, dawn.boundary.roots, info["first_liquid"], raw)
        checkify.check(
            (jnp.max(jnp.abs(us - info["us"][-1])) < 1e-10)
            & (jnp.max(jnp.abs(roots - info["after"][-1])) < 1e-10)
            & (jnp.max(jnp.abs(h - info["us"].sum(-1))) < 1e-10),
            "first supply",
        )
        return direction(p, norm, site, dawn, params, seed, enc, target), extremes(), out.end.humrel

    t = time.perf_counter()
    err, ((balance, (ad, (fd, changed, ledger))), dry, h) = jax.device_get(
        jax.jit(checkify.checkify(single))(p, norm, row.site, before, row.params, row.seed, day, label)
    )
    err.throw()
    require(not np.any(changed) and ledger.max() < 1e-8 and np.isfinite(ad).all() and np.all(ad > 0), "unstable FD")
    np.testing.assert_allclose(fd, np.repeat(ad[:, None], 2, axis=1), rtol=5e-5, atol=1e-9)
    return dict(
        day=idx + 1,
        ad=ad.tolist(),
        fd=fd.tolist(),
        switches=changed.tolist(),
        steps=[1e-6, 2e-7],
        seconds=time.perf_counter() - t,
        dry_peak=float(dry[1]),
        supply=float(h),
        closure=float(max(balance, ledger.max())),
        max_abs=float(abs(ad[:, None] - fd).max()),
    )


def physics(home, db, vector, norm):
    t = perf_counter()
    _, base = ravel_pytree(old_network.initialize(engine.SEED))
    runner = stream.Runner(vector, norm, 2)
    pars = (base(jax.device_put(vector)), runner.unpack(runner.initial.weights))
    functions = [jax.jit(checkify.checkify(partial(trajectory, revised=k))) for k in (False, True)]
    result = []
    for site in spec.CASES:
        old_end = new_end = None
        previous = None
        for year in (1961, 1966):
            row, meta = db.sample(site, year)
            if year == 1961:
                old_end = new_end = old.begin(row.initial)
            else:
                for key in ("humrel", "qsurf"):
                    np.testing.assert_array_equal(getattr(row.initial.column.fast, key), previous[key])
            target = row.target.original
            previous = dict(humrel=target.supply[-1, -1], qsurf=target.qsurf[-1, -1])
            all_rows = []
            for fn, p, state in zip(functions, pars, [old_end, new_end], strict=True):
                err, values = jax.device_get(fn(p, norm, row.site, state, row.params, row.seed, row.days))
                err.throw()
                all_rows.append(values)
            (old_end, original), (new_end, new) = all_rows
            delta = match(original[:-2], new[:-2], 1e-8)
            ends, recs, h, q, _, _, _, _, hi, qi, extra, margin = new
            np.testing.assert_array_equal(recs.clock, row.days.end_clock)
            np.testing.assert_array_equal(hi[:, 1:], h[:, :-1])
            np.testing.assert_array_equal(qi[:, 1:], q[:, :-1])
            np.testing.assert_array_equal(hi[1:, 0], h[:-1, -1])
            np.testing.assert_array_equal(qi[1:, 0], q[:-1, -1])
            np.testing.assert_array_equal(hi[0, 0], getattr(state.boundary, "humrel"))
            np.testing.assert_array_equal(qi[0, 0], getattr(state.boundary, "qsurf"))
            require(np.max(extra) < 1e-8 and recs.balance.max() < 1e-8, "zero residual")
            peaks = extra.max(0)
            # Require exactly zero network output. The two independent FP64 profile
            # projections can differ by an ulp after XLA fusion. Discrete gates are still exact.
            np.testing.assert_array_equal(peaks[0], 0.0)
            require(peaks[4] <= 32 * np.finfo(np.float64).eps, "roundoff in repeated projection")
            gaps = {
                key: match(original[i], new[i], 1e-8)
                for i, key in enumerate(
                    ("state", "carbon_controls", "h", "q", "wetness", "soil_k", "flux", "routes", "h_in", "q_in")
                )
            }
            sw = row.days.air.swdown
            slots = np.array([0, 1, 364, 365, 1824])
            for key, y, z in (("supply", h, target.supply), ("qsurf", q, target.qsurf)):
                check = [loss_reference.exchange_slot(key, y[i], z[i], sw[i]) for i in slots]
                actual = jax.vmap(lambda d, s: objective.daylight(key, d, s))(y[slots] - z[slots], sw[slots])
                np.testing.assert_allclose(actual, check, rtol=1e-11, atol=1e-12)
            leaf = np.r_[state.plant.lai, ends.plant.lai[:-1]].reshape(5, 365)
            label = row.target.lai.reshape(5, 365)
            actual = jax.vmap(lambda a, b: objective.leaf(a, b, spec.SIGMA[(year - 1961) // 5]))(
                leaf.mean(1), label.mean(1)
            )
            np.testing.assert_allclose(
                actual.mean(), loss_reference.leaf_slot(year, leaf, label), rtol=1e-10, atol=1e-12
            )
            wet = row.days.air.precip_rain.sum(1) > 0
            record = dict(
                site=site,
                first=year,
                receipt=meta["receipt"],
                maximum=delta,
                end=match(old_end, new_end, 1e-8),
                gaps=gaps,
                clock=int(new_end.clock),
                peak=float(recs.balance.max()),
                min_supply=float(h.min()),
                minimum_margin=float(margin.min()),
                negative=int((recs.obs[:, 0] < 0).sum()),
                rain_transitions=int((wet[1:] != wet[:-1]).sum()),
                low_lai=int((leaf <= 0.01).sum()),
                growth=match(original[1].obs[364::365], recs.obs[364::365], 1e-8),
                first_pass=peaks.tolist(),
                leaf_loss=float(actual.mean()),
            )
            if not result:
                valid = (recs.active.any(1)) & (h.max(1) > 0) & (~row.days.new_year) & (leaf.ravel() > 0.01)
                require(np.any(valid), "no illuminated active day")
                idx = int(np.argmax(np.where(valid, margin, -np.inf)))
                before = jax.tree.map(lambda x: x[idx - 1], ends)
                record["direction"] = check_day(pars[1], norm, row, before, idx)
            result.append(record)
            print("control", record, flush=True)
    return dict(blocks=result, days=7300, seconds=perf_counter() - t, updates=0)


def parity(home, db, vector, norm):
    """Two old-loss VJPs, old vector and expanded vector. Discard both proposals."""
    runner = stream.Runner(vector, norm, 2)
    old_runner = fit_stream.Runner(norm, 2)
    old_state = fit_stream.fresh(vector)
    keys = [(s, 1961) for s in spec.CASES]
    rows, meta = workflow.read_batch(db, keys)
    reference = [ex._replace(target=ex.target.original) for ex in rows]
    x, _ = old_runner.transfer(list(enumerate(reference)))
    y, _ = runner.transfer(list(enumerate(rows)))
    trial = []
    for current, inputs, state, baseline in ((old_runner, x, old_state, True), (runner, y, runner.initial, False)):
        if baseline:
            exe, build = candidate.compile_step(current.unpack, current.decay, state, current.norm, inputs, False)
            lr = jnp.float64(candidate.LR)
        else:
            exe, build = update.build(current, state, inputs, old_loss=True)
            lr = jnp.array([candidate.LR, candidate.LR])
        args = (state, current.norm, *inputs[:2], lr, jnp.full(5, 0.2), inputs[2])
        if baseline:
            args += (jnp.array(True),)
        timing = []
        for _ in range(2):
            t = perf_counter()
            output = jax.block_until_ready(exe(*args))
            timing.append(perf_counter() - t)
        error, stats, grad, entry, _, _, end = output[:7]
        error.throw()
        require(bool(stats["valid"]), "invalid parity step")
        named = current.unpack(grad)
        parts = None
        if not baseline:
            parts = np.asarray(stats["grad_parts"]).tolist()
            del named["correction"]
        trial.append(
            (
                stats,
                ravel_pytree(named)[0],
                entry,
                end,
                dict(build=build, seconds=timing, norm=gradient.describe(grad), parts=parts),
            )
        )
    (a, g, dx, x1, oldtime), (b, g2, dy, x2, newtime) = trial
    gaps = {k: match(a[k], b[k], 1e-9) for k in ("loss", "components", "prediction", "reference", "events", "clock")}
    gaps.update(weight=match(g, g2, 1e-9), entry=match(dx, dy, 1e-9), state=match(x1, x2, 1e-8))
    require(newtime["parts"][1] == 0.0 and min(newtime["parts"][2:]) > 0.0, "zero layer chain rule")
    print("parity", gaps, flush=True)
    return dict(
        keys=list(map(list, keys)),
        receipts=meta["teacher"],
        gaps=gaps,
        old=oldtime,
        new=newtime,
        old_loss=float(a["loss"]),
        new_loss=float(b["loss"]),
        published=0,
    )


def main(mode, home):
    vector, norm, _ = data.parent()
    result = {"physics": physics, "parity": parity}[mode](home, data.Training(), vector, norm)
    train.sealed(home / (mode + ".json"), dict(design=spec.PIN, **result))
