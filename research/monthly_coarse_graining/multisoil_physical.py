"""Independent D5 compact control, without a trace or access to native states."""

from time import perf_counter, process_time

import numpy as np

from . import bridge_cold_run as cold
from . import compact_package as pkg
from . import compact_run
from . import multisoil_common as common
from . import multisoil_input as inputs
from . import teacher50_run as blocks
from . import teacher50_store as store
from .delivery_capture import verify

SOURCES = tuple(
    dict.fromkeys(
        (
            *inputs.SOURCES,
            *pkg.SOURCES,
            *blocks.SOURCES,
            "multisoil_physics",
            "multisoil_physical",
            "compact_model",
            "compact_run",
            "bridge_cold_model",
            "bridge_cold_run",
            "hybrid_run",
        )
    )
)


def check_texture(site, cls):
    """Validate every incoming site on the host, before choosing a compiled kernel."""
    from . import compact_water as water

    verify(type(site.water) is water.WaterConfig, "unbound physical packet required")
    index = np.asarray(site.heat.njsc)
    verify(
        index.shape == (1,)
        and index.dtype.kind in "iu"
        and int(index[0]) == cls
        and cls in common.CLASSES
        and bool(water.texture_matches(site.water, site.heat.njsc)),
        "unsupported or mismatched physical packet",
    )


def bind2(fn):
    """Keep the historical scalar water constants *inside* the traced physical function."""
    from . import compact_water as water

    def apply(site, *args):
        return fn(site._replace(water=water.StaticUSDA2(*site.water)), *args)

    return apply


class Kernels(blocks.Kernels):
    def __init__(self, report):
        super().__init__(report)
        self.cls = report["njsc"]
        report["water_thresholds"] = "legacy2" if self.cls == 2 else "indexed"

    def __call__(self, key, fn, args):
        check_texture(args[0], self.cls)
        return super().__call__(key, bind2(fn) if self.cls == 2 else fn, args)


def check_origin(root, site, folder, digest):
    from .multisoil_physics import audit_deck

    weather, _ = common.verified(folder, site, "input", digest)
    paper, deck = common.paper(root, site)
    verify(paper == weather["paper"], "changed original deck")
    return dict(paper=paper, materials=weather["materials"], controls=audit_deck(deck))


def run(args, report):
    import jax

    from . import bridge_cold_model, compact_model

    before = perf_counter(), process_time()
    folder = args.output.parent / args.inputs
    start, days, _, digest = inputs.load(folder, args.site)
    report.update(inputs=digest, files={}, years={}, **check_origin(args.root, args.site, folder, digest))
    init, days = jax.block_until_ready(jax.device_put((start, days)))
    site, state, params, seed = (init[k] for k in ("site", "column", "params", "seed"))
    amount = float(start["seed"][:12].sum())
    verify(int(state.clock) == 0 and len(days.end_clock) == 18250, "origin and length")
    report.update(load=store.elapsed(before))
    call = Kernels(report)

    def save(name, fields):
        report["files"][name] = store.saved(args.output / (name + ".npz"), fields)

    day = jax.tree.map(lambda a: a[0], days)
    state, one, step = call("first", bridge_cold_model.physical_first, (site, state, params, seed, day))
    after = jax.device_get(state)
    save("step1", pkg.flatten(step))
    save("day1", pkg.flatten(dict(column=after)))
    print("compact", args.site, "origin", np.asarray(one.obs), flush=True)
    chunks = [jax.tree.map(lambda x: np.asarray(x)[None], one)]
    for i, year in enumerate(store.YEARS):
        lo, hi = max(365 * i, 1), (i + 1) * 365
        report["active"] = year
        verify(int(state.clock) == 48 * lo, "year input")
        old = jax.device_get(state)
        data = jax.tree.map(lambda a: a[lo:hi], days)
        state, daily = call(str(hi - lo), compact_model.integrate, (site, state, params, data))
        verify(int(state.clock) == 48 * hi, "year output")
        end, rows = jax.device_get((state, daily))
        chunks.append(rows)
        save(str(year), pkg.flatten(dict(column=end)))
        fields = pkg.flatten(rows)
        verify(len(fields) == 33, "daily schema")
        check = compact_run.audit(fields, old, end, int(i == 0), year)
        report["years"][str(year)] = dict(
            closure=check["closure"],
            min_K=check["min_soil_K"],
            first_clock=int(fields["clock"][0]),
            last_clock=int(end.clock),
        )
        if year <= 1962 or year % 5 == 0:
            print("through", year, rows.obs[-1, 2:4], report["calls"][-1]["wall_s"], flush=True)
    del report["active"]
    daily = pkg.flatten(jax.tree.map(lambda *values: np.concatenate(values), *chunks))
    report.update(audit=cold.audit("physical", daily, after, end, amount))
    verify(report["audit"]["last_clock"] == 876000, "open-loop clock")
    save("daily", daily)
    for name in ("cpu_s", "wall_s"):
        report["simulate_" + name] = sum(v[name] for v in report["calls"])
        report["build_" + name] = sum(v[k][name] for v in report["builds"].values() for k in ("lower", "compile"))


def load(folder, site, inputs, *, pin=None):
    """Re-read every numeric field and the complete establishment and closure ledger."""
    r, digest = common.verified(folder, site, "physical", pin)
    verify(r["inputs"] == inputs, "control weather mismatch")
    clocks = [48] + [i * 17520 for i in range(1, 51)]
    verify([u["clock"] for u in r["calls"]] == clocks, "control continuity")
    verify([u["kernel"] for u in r["calls"]] == ["first", "364"] + ["365"] * 49, "control mode")
    files = {k: pkg.read_npz(folder / (k + ".npz"), v) for k, v in r["files"].items()}
    daily = files.pop("daily")
    verify(set(files) == {"day1", "step1", *map(str, store.YEARS)}, "control snapshots")
    start = pkg.rebuild(files["day1"])["column"]
    end = pkg.rebuild(files["2010"])["column"]
    audit = cold.audit("physical", daily, start, end, r["audit"]["amount"])
    verify(r["audit"] == audit and audit["days"] == 18250, "re-read control")
    for i, year in enumerate(store.YEARS, 1):
        verify(files[str(year)]["column.clock"] == 17520 * i, "December clock")
    return r, digest, daily, files


if __name__ == "__main__":
    parser = common.parser(__doc__)
    parser.add_argument("--inputs", default="input-01", choices=["input-01", "input-02"])
    common.job(parser.parse_args(), "physical", SOURCES, run)
