"""Independent D9 response checks. Never changes a parameter, checkpoint or score in the training tree."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import jax
import jax.numpy as jnp
import numpy as np

from . import atlas_data as data
from . import atlas_eco as eco
from . import atlas_plan as plan
from . import atlas_switch as signals
from . import compact_package as pkg
from . import compact_run
from . import multisoil_common as common
from . import teacher50_store as store
from .delivery_capture import sha, verify
from .fit_horizon import write

DRY = "221.0-089.0"
INDEX = {DRY: "750161ab7c831333be571a95144e065a2cc62cb0b82bfd0f8f9da4d5655b0b0b", eco.SITE: eco.INPUT}
CONFIG = "3a9a2d818a442879ce5b52fc2365d64ae004473f15840ca5a8847e72ba306ae9"
CASES = {"january": (eco.SITE, 367, 393), "rewet": (DRY, 625, 651), "cold": (eco.SITE, 1, 730)}
SLOPE = "MAINT_RESP_SLOPE_C"
PHYSICS = {
    "sweep": eco.CHECKS["sweep"],
    "january": "8e931af2c51b9cccb3fca3744b2f43a29880444561c1aed671c21ea7877e7cde",
    "reference": "5a73874df7fd108ec00485da86ea5f2066321cd13f93beb63294608c54a06867",
}
SOURCES = tuple(
    dict.fromkeys((*eco.SOURCES, "atlas_switch", "atlas_response", "root_replay", "rooted_boundary", "daily_canopy"))
)


def physical(root, m, c, kind):
    """Existing shared 141 evidence. Only use the corresponding parameter history."""
    path = root / eco.REF / (kind + "-141-01")
    r, pin = store.sealed(path, PHYSICS[kind])
    verify(
        r["site"] == c["site"] == eco.SITE
        and r["protocol"] == m["version"]
        and r["runtime"] == m["runtime"]
        and r["physics"] == m["physics"] == plan.meta.TREE
        and all(r[k] == c[k] for k in ("identity", "params", "fixed_arjv", "files")),
        "physical comparison",
    )
    cold = kind == "sweep"
    first, last = (1, 730) if cold else (367, 393)
    if not cold:
        verify(
            r["engine"] == ("compact" if kind == "january" else "full_jax")
            and (r["first_day"], r["last_day"], r["inlet_clock"]) == (first, last, 366 * 48),
            "shared window",
        )
    yy = pkg.read_npz(path / "base.npz", r["base"])["obs"][:, :6]
    axis = r["axes"][SLOPE]
    dy = pkg.read_npz(path / (SLOPE + ".npz"), axis["tangent"])["jvp"][:, :6]
    verify(yy.shape == dy.shape == (last - first + 1, 6), "reference dates")
    out = {}
    for h in eco.H:
        (probe,) = [v for v in axis["probes"] if v["h"] == h]
        pair = pkg.read_npz(path / f"{SLOPE}-{h:g}.npz", probe["sha"])["obs"][:, :, :6]
        stat = signals.summarize(yy, dy, *pair, h, first)
        if not cold:
            np.testing.assert_allclose(
                [stat["window"][k] for k in ("jvp", "left", "right", "central")],
                np.asarray(probe["window_jvp_left_right_central"])[:, :6],
                atol=1e-9,
                rtol=1e-12,
            )
        out[str(h)] = stat
    return dict(pin=pin, first=first, last=last, steps=out)


def wet_window(humrel):
    positive = (np.asarray(humrel) > 1e-8).sum(axis=1)
    verify(positive.shape == (730,), "two noleap years")
    candidates = np.flatnonzero((positive[:-1] == 0) & (positive[1:] >= 12)) + 2
    days = [int(d) for d in candidates if 15 <= d <= 717 and not 353 <= d <= 378]
    verify(days, "no internal dry to wet crossing")
    return days[0], positive


def points(first, last, events):
    if first != 1:
        return np.arange(first, last + 1)
    keep = {1, 2, 226, 227, 228, 365, 366, 367, 389, 390, 391, 393, 730}
    for row in events.values():
        for event in row.values():
            if "day" in event:
                keep.update((event["day"] - 1, event["day"], event["day"] + 1))
    return np.array(sorted(d for d in keep if first <= d <= last))


def callbook(args, report, unit):
    def compile(key, fn):
        exe, build = compact_run.compile_checked(fn, *args, unit)
        report["build"][key] = build

        def execute(x):
            result, cost = compact_run.execute(exe, *args, x)
            report["calls"].append(dict(key=key, **cost))
            return jax.device_get(result)

        return execute

    return compile


def archive_states(folder, opening):
    leaves, tree = jax.tree_util.tree_flatten_with_path(opening)
    names = [jax.tree_util.keystr(k) for k, _ in leaves]
    fields = {f"state_{i}": np.asarray(x) for i, (_, x) in enumerate(leaves)}
    return dict(pin=store.saved(folder / "entry.npz", fields), leaves=names, tree=str(tree))


def execute(folder, row, case, p, norm, first, last):
    unit = jnp.ones(4)
    slope = jnp.eye(4)[1]
    args = jax.device_put((case, p, norm))
    if first == 1:
        opening = ()
    else:
        trial = signals.slice_case(case, 0, first - 1)
        exe, row["build"]["origin"] = compact_run.compile_checked(signals.cold, trial, p, norm)
        opening, cost = compact_run.execute(exe, trial, p, norm)
        row["calls"].append(dict(key="origin", **cost))
        verify(int(opening[0].clock) == (first - 1) * 48, "fixed inlet")
        row["opening"] = archive_states(folder, opening[0])
        del exe
        # Direct uncut nominal run tests both the annual boundary and exact daily alignment.
        exe, row["build"]["whole"] = compact_run.compile_checked(signals.cold, *args)
        (_, daily), cost = compact_run.execute(exe, *args)
        row["calls"].append(dict(key="whole", **cost))
        uncut = np.asarray(daily.obs[first - 1 :])
        del exe, daily
    make = callbook((*args, opening), row, unit)
    fn = partial(signals.basic, first=first)
    trace = partial(signals.observed, first=first)
    forward = make("forward", fn)
    y = forward(unit)
    raw = dict(base=y, days=np.arange(first, last + 1))
    verify(y.shape == (last - first + 1, 6), "noleap response")
    if first != 1:
        row["uncut_delta"] = float(abs(uncut - y).max())
        raw["uncut"] = uncut
    real = {"base": y}
    for h in eco.H:
        for sign in (-1, 1):
            key = f"{sign * h:+g}"
            real[key] = forward(unit + sign * h * slope)
            raw[key] = real[key]
    del forward
    tangent = make("jvp", partial(signals.tangent, fn))
    primal, dy = tangent(slope)
    raw.update(jvp=dy, primal=primal)
    row["primal_delta"] = float(abs(primal - y).max())
    del tangent
    reverse = make("vjp", partial(signals.backward, fn))
    v = reverse(unit)
    raw.update(vjp_agb=v)
    row["agb_reverse_slope"] = float(v[1])
    row["agb_tangent_slope"] = float(dy[-1, 2])
    row["agb_transpose_delta"] = float(abs(v[1] - dy[-1, 2]))
    del reverse
    row["steps"] = {str(h): signals.summarize(y, dy, real[f"{-h:+g}"], real[f"{h:+g}"], h, first) for h in eco.H}
    row["daily"] = store.saved(folder / "daily.npz", raw)
    print(row["case"], "daily", row["daily"], row["agb_tangent_slope"], row["agb_reverse_slope"], flush=True)
    observed = make("observed", trace)
    monitor = {}
    observed_delta = {}
    branch = {}
    check = {}
    for label, original in real.items():
        q = unit if label == "base" else unit + float(label) * slope
        yy, extra = observed(q)
        observed_delta[label] = float(np.max(abs(yy - original)))
        controls, check[label] = signals.replay(
            extra, np.asarray(case.site.initial_roots), np.asarray(case.days.new_year[first - 1 :])
        )
        x = monitor[label] = dict(**extra, **controls, obs=yy)
        branch[label] = signals.switches(yy, x)
    del observed
    observed_jvp = make("observed_jvp", partial(signals.observed_tangent, trace))
    y2, dy2, aux = observed_jvp(slope)
    verify(aux.keys() == extra.keys(), "instrumented primal fields")
    del observed_jvp
    row["recording"] = dict(
        forward_max=observed_delta,
        jvp_max=float(np.max(abs(dy2 - dy))),
        primal_max=float(np.max(abs(primal - y2))),
        replay=check,
    )
    row["recording"]["comparable"] = bool(
        max(observed_delta.values()) <= 1e-10
        and row["recording"]["jvp_max"] <= 1e-8
        and row["recording"]["primal_max"] <= 1e-10
        and row.get("uncut_delta", 0.0) <= 1e-10
    )
    events = row["switches"] = {
        k: signals.changes(branch["base"], other, first) for k, other in branch.items() if k != "base"
    }
    kept = points(first, last, events)
    fields = dict(
        days=kept,
        recorded_jvp=dy2,
        recorded_primal=y2,
        jvp_wet=aux["wet"][kept - first],
        jvp_photo=aux["photo"][kept - first],
    )
    for label, x in monitor.items():
        for k, t in x.items():
            fields[label + "__" + k] = np.asarray(t) if k.startswith("enter_") else np.asarray(t)[kept - first]
    row["trace"] = store.saved(folder / "trace.npz", fields)
    row["kept"] = kept.tolist()
    row["supply_steps"] = ((monitor["base"]["supply"] > 1e-8).sum(axis=1)).tolist()


def run(a):
    start = perf_counter(), process_time()
    data.active(a.root)
    verify(sha((plan.HERE / "ATLAS_RESPONSE.md").read_bytes()) == CONFIG and a.epoch >= 1, "diagnostic contract")
    proc, ident = common.runtime(a)
    site, first, last = CASES[a.case]
    plan.fit_only([site])
    runner, model = eco.roll.endpoint(a.root, a.epoch, a.attempt, a.pin)
    fit, _ = store.sealed(eco.roll.fit.folder(a.root, a.epoch, a.attempt), a.pin)
    index = INDEX[site]
    verify(fit["binding"]["sites"][site]["pin"] == index and fit["runtime"] == ident, "same training inputs")
    record, _ = data.index(a.root, site, pin=index)
    verify(record["strict"] and record["eligible"] and record["runtime"] == ident, "strict nominal case")
    ex = data.read(a.root, site, "index-01", index, training=False)
    case = signals.slice_case(ex.case, 0, last)
    p, norm = runner._weights
    row = dict(
        case=a.case,
        site=site,
        first=first,
        last=last,
        model=model,
        index=index,
        h=eco.H,
        aim=SLOPE,
        params=np.asarray(case.params).tolist(),
        arjv=float(case.site.arjv),
        physics=plan.meta.TREE,
        protocol=plan.PROTOCOL,
        study=CONFIG,
        runtime=ident,
        source=common.scripts(SOURCES),
        build={},
        calls=[],
    )
    np.testing.assert_array_equal(case.days.end_clock, np.arange(1, last + 1) * 48)
    if site == eco.SITE:
        spec, c = eco.protocol(a.root, ident)
        np.testing.assert_array_equal(case.params, c["params"])
        verify(row["arjv"] == c["fixed_arjv"] and spec["params"][1] == SLOPE, "shared direction")
        kinds = ("sweep",) if first == 1 else ("january", "reference")
        row["references"] = {k: physical(a.root, spec, c, k) for k in kinds}
    else:
        center, wet = wet_window(ex.sample.target.humrel[:730])
        verify(center == 638 and first == center - 13 and last == center + 13, "dry selection")
        row["teacher_supply_steps"] = wet[first - 1 : last].tolist()
    folder = a.root / data.OUT / "response" / model["name"] / f"{a.case}-{a.run:02}"
    folder.mkdir(exist_ok=False, parents=True)
    write(folder / "inputs.json", row)
    execute(folder, row, case, p, norm, first, last)
    row.update(peak_mib=proc.memory_info().peak_wset / 2**20, **store.elapsed(start))
    print(folder, store.seal(folder, row), row["recording"]["comparable"], row["wall_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "cache"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--run", type=int, default=1)
    p.add_argument("--case", choices=CASES, required=True)
    run(p.parse_args())
