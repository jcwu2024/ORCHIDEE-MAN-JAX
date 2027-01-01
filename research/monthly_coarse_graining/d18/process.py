"""Paired forward comparison. Teachers never enter the forecast except as the assigned start."""

import io
import time
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify
from jax.flatten_util import ravel_pytree

from .. import carbon_pilot, forge_bench, forge_steps
from ..d17 import engine, model, network, readers, route, split
from ..d17.split import require
from . import diagnostic, frozen, metrics


def prediction(p, norm, site, state, params, seed, days):
    """No teacher targets. Exactly the D17 control sequence, with extra daily outputs."""

    def year(start, weather):
        model.check_start(site, start, params)
        encoded = network.atmosphere(p, norm, weather)

        def day(old, forcing):
            end, r, x = model.advance(p, norm, site, old, params, seed, forcing)
            b = end.boundary
            h = jnp.concatenate((old.boundary.humrel[None], x.fields.humrel[:-1]))
            q = jnp.concatenate((old.boundary.qsurf[None], x.fields.qsurf[:-1]))
            extra = jnp.stack(
                (
                    old.plant.lai,
                    old.plant.carbon[0],
                    h.mean(),
                    0.5 * (h <= 1e-8).sum(),
                    q.mean(),
                    x.fields.growth.mean(),
                    jnp.dot(x.fields.stempdiag.mean(0), site.geometry.root_weights),
                    x.surface.mean(),
                )
            )
            water = jnp.stack((b.store, b.snow, 0.5 * r.active.sum(), x.flux.sum()))
            data = jnp.concatenate((r.obs, extra, x.flux.sum(0), x.routes, water, b.mc, b.ptn, b.roots, b.us))
            return end, (r, data)

        end, (r, values) = jax.lax.scan(day, start, encoded)
        ok = engine.finite((r, end, values)) & (r.balance.max() < 1e-8) & jnp.all(r.clock == weather.end_clock)
        return end, (values, r.balance.max(0), ok)

    years = jax.tree.map(lambda v: v.reshape(5, 365, *v.shape[1:]), days)
    end, (data, residual, ok) = jax.lax.scan(year, state, years)
    return end, (
        data.reshape(1825, len(metrics.COLUMNS)),
        residual.max(),
        ok.all(),
        carbon_pilot.biomass(state.plant.carbon),
    )


def targets(ex, raw):
    """Validation only. Daily signed components and carbon clocks follow the mother packet."""
    y = ex.target
    h, q = raw["humrel"], raw["qsurf"]
    carbon = np.vstack((ex.initial.column.plant.carbon[None], raw["carbon"][:-1]))
    lai = raw["lai"]
    np.testing.assert_allclose(lai, carbon[:, 0] * 0.0153, atol=1e-10, rtol=0)
    extras = np.column_stack(
        (
            lai,
            carbon[:, 0],
            h.mean(1),
            0.5 * (h <= 1e-8).sum(1),
            q.mean(1),
            y.growth.mean(1),
            y.soil_k.mean(1) @ ex.site.geometry.root_weights,
            y.surface_k.mean(1),
        )
    )
    water = np.column_stack((y.store, y.swe, 0.5 * raw["active"].sum(1), y.flux.sum((1, 2))))
    t = np.column_stack((y.obs, extras, y.flux.sum(1), y.routes, water, y.moisture, y.temperature, y.roots, y.us))
    require(t.shape == (1825, len(metrics.COLUMNS)) and np.isfinite(t).all(), "daily target")
    return t


def load(db, stations, y, threads):
    ready = {}
    faults = {}
    for s, fn in readers.pending(stations, lambda site: db.load(site, y), threads):
        try:
            ex, meta, raw, pin = fn()
            ready[s] = (ex, meta, targets(ex, raw), pin)
        except Exception as exc:
            faults[s] = f"{type(exc).__name__}: {exc}"
    return ready, faults


def combine(items):
    return jax.tree.map(lambda *v: np.stack(v), *items)


def store(dest, name, data):
    raw = io.BytesIO()
    np.savez_compressed(raw, **data)
    return route.write(dest / name, raw.getvalue())


def run_group(db, stations, width, epochs, weights, norm, reference, runner, dest, index, threads):
    live = {n: {} for n in epochs}
    origins = {}
    failures = {n: [] for n in epochs}
    chunks = []
    costs = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as io_pool:
        future = io_pool.submit(load, db, stations, 1961, threads)
        for first in route.YEARS:
            t = time.perf_counter()
            ready, errors = future.result()
            wait = time.perf_counter() - t
            if first < 2006:
                future = io_pool.submit(load, db, stations, first + 5, threads)
            for s, reason in errors.items():
                for n in epochs:
                    failures[n].append([s, first, "input", reason])
            if errors:
                print("input issues", first, errors, flush=True)
            if not ready:
                live = {n: {} for n in epochs}
                continue
            for s, (ex, _, ref, pin) in ready.items():
                require(origins.setdefault(s, pin) == pin, "site or parameter drift")
                for n in epochs:
                    offset = first - 1961
                    np.testing.assert_array_equal(ref[364::365, 2:4], reference[n][s]["reference"][offset : offset + 5])
            go = list(ready)
            lanes = go + [go[-1]] * (width - len(go))
            inputs = [ready[s][0] for s in lanes]
            driver = forge_steps.stack(*[(x.site, x.params, x.seed, x.days) for x in inputs])
            # Only static context and forcing are transferred here. No labels.
            site, params, seed, days = jax.device_put(jax.tree.map(lambda a: np.concatenate((a, a)), driver))
            start = [model.begin(x.initial) for x in inputs]
            for n in epochs:
                current = live[n]
                # Padding after a broken A path is never scored or re-admitted.
                a = [current.get(s, start[i]) for i, s in enumerate(lanes)]
                xs = combine([*a, *start])
                args = jax.block_until_ready((weights[n], norm, site, jax.device_put(xs), params, seed, days))
                if "fn" not in runner:
                    fn = jax.jit(jax.vmap(checkify.checkify(prediction), in_axes=(None, None, 0, 0, 0, 0, 0)))
                    exe, runner["build"] = forge_bench.build(fn, args)
                    runner["fn"] = exe
                    print("build", runner["build"], flush=True)
                t = time.perf_counter()
                err, (end, (matrix, closure, ok, init)) = jax.device_get(jax.block_until_ready(runner["fn"](*args)))
                elapsed = time.perf_counter() - t
                costs.append([n, first, wait, elapsed])
                wait = 0.0
                live[n] = {}
                for i, s in enumerate(go):
                    ref = ready[s][2]
                    ri = init[i + width]
                    history = reference[n][s]
                    offset = first - 1961
                    y0 = np.zeros(2) if first == 1961 else history["reference"][offset - 1]
                    np.testing.assert_allclose(ri, y0, rtol=1e-12, atol=1e-10)
                    if first == 1961 and ok[i] and ok[i + width]:
                        np.testing.assert_allclose(matrix[i], matrix[i + width], rtol=1e-11, atol=1e-10)
                    for arm, j in enumerate((i, i + width)):
                        if arm == 0 and first != 1961 and s not in current:
                            failures[n].append([s, first, "A", "missing predecessor"])
                            continue
                        why = jax.tree.map(lambda a: a[j], err).get()
                        if why or not ok[j] or int(end.clock[j]) != (offset + 5) * 17520:
                            failures[n].append([s, first, "AB"[arm], why or "clock/finite/closure"])
                            continue
                        gap = 0.0
                        if not arm:
                            orig = np.asarray(history["predicted"][offset : offset + 5])
                            gap = float(np.max(abs(matrix[j, 364::365, 2:4] - orig)))
                            live[n][s] = jax.tree.map(lambda a: a[j].copy(), end)
                        details = s in metrics.SITES
                        values = metrics.score(matrix[j], ref, init[j], ri, details)
                        chunks.append(
                            (
                                n,
                                s,
                                first,
                                arm,
                                float(closure[j]),
                                gap,
                                int(end.clock[j]),
                                int((matrix[j, :, 0] < 0).sum()),
                                values,
                            )
                        )
                print(
                    "paired",
                    n,
                    index,
                    first,
                    len(go),
                    "issues",
                    len(failures[n]),
                    "seconds",
                    round(elapsed, 3),
                    "elapsed",
                    round(time.perf_counter() - t0, 2),
                    flush=True,
                )
    if not chunks:
        row = dict(
            stations=stations, epochs=epochs, seconds=time.perf_counter() - t0, rows=0, costs=costs, failures=failures
        )
        route.write(dest / f"pair-{index:02}.json", route.encode(row))
        return row
    keys = ["epoch", "site", "first", "arm", "closure", "alignment", "clock", "negative"]
    data = {k: np.asarray([r[j] for r in chunks]) for j, k in enumerate(keys)}
    for k in ("daily", "years", "origin", "delta", "net", "dawn"):
        data[k] = np.stack([r[-1][k] for r in chunks])
    selected = [j for j, r in enumerate(chunks) if "months" in r[-1]]
    data["detail"] = np.asarray(selected, dtype=int)
    if selected:
        data["months"] = np.stack([chunks[j][-1]["months"] for j in selected])
    file = f"pair-{index:02}.npz"
    row = dict(
        stations=stations,
        epochs=epochs,
        seconds=time.perf_counter() - t0,
        rows=len(chunks),
        costs=costs,
        failures=failures,
        alignment=float(data["alignment"].max()),
        aligned=bool(data["alignment"].max() <= 1e-6),
        peak=float(data["closure"].max()),
        path=file,
        sha256=store(dest, file, data),
    )
    route.write(dest / f"pair-{index:02}.json", route.encode(row))
    print("group", index, len(chunks), row["alignment"], row["peak"], flush=True)
    return row


def main(mode, dest):
    require(mode in ("pair", "best", "later"), "diagnostic mode")
    db = diagnostic.Validation()
    full = (*metrics.SITES, *(s for s in split.groups()["validation"] if s not in metrics.SITES))
    require(set(full) == set(db.stations) and len(full) == 67, "validation assignment")
    jobs = {
        "pair": (metrics.SITES[:2], (6,), 2),
        "best": (full, (6,), 8),
        "later": (full, (8, 11), 8),
    }
    sites, epochs, width = jobs[mode]
    require(len(set(sites)) == len(sites) and set(sites) <= set(db.stations), "validation membership")
    bound, normalization = frozen.settings()
    norm = jax.device_put(normalization)
    _, unpack = ravel_pytree(network.initialize(engine.SEED))
    weights, rows = {}, {}
    for n in epochs:
        vector, rows[n] = frozen.endpoint(n, bound)
        weights[n] = unpack(jax.device_put(vector))
        require(set(rows[n]) == set(db.stations), "same validation stations")
    runner = {}
    groups = []
    for i in range(0, len(sites), width):
        group = run_group(db, sites[i : i + width], width, epochs, weights, norm, rows, runner, dest, len(groups), 2)
        groups.append(group)
        if i == 0:
            require(
                group["rows"] == len(stations_check := group["stations"]) * len(epochs) * 20
                and group["aligned"]
                and not any(group["failures"].values()),
                f"check initial GPU group against r15 before scaling: {stations_check}",
            )
    report = dict(
        sites=sites,
        epochs=epochs,
        build=runner.get("build"),
        width=width,
        groups=groups,
        source=route.BIND,
        release=frozen.REV,
        columns=metrics.COLUMNS,
        order=metrics.ORDER,
    )
    route.write(dest / "paired.json", route.encode(report))
    require(
        all(
            g.get("aligned") and g["rows"] == len(g["stations"]) * len(epochs) * 20 and not any(g["failures"].values())
            for g in groups
        ),
        "incomplete pair coverage or alignment",
    )
