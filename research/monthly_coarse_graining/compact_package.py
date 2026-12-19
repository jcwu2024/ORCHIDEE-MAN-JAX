"""Export an independent atmospheric sequence and compact initial column.

Only export needs a trusted native restart and source reference data. The
runner uses the resulting numeric NPZ, JSON and optional learned weights.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_driver as driver
from .coupled_horizon import restore_weights
from .delivery_capture import prepare, sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .hybrid_inputs import checked
from .memory_inputs import runtime

SOURCES = (
    "compact_package",
    "compact_driver",
    "compact_prepare",
    "compact_model",
    "compact_exchange",
    "compact_safe_c3",
    "compact_energy",
    "compact_water",
    "compact_heat",
    "compact_surface",
    "compact_carbon",
    "coupled_horizon",
    "carbon_pilot",
    "feedback",
    "native_carbon_inputs",
    "water_decoder",
    "water_ledger",
    "network_cost",
    "causal_water",
    "flux_replay",
    "decoder_weather",
    "delivery_capture",
    "hybrid_run",
    "hybrid_inputs",
    "fit_water",
    "fit_horizon",
    "memory_inputs",
    "paired_cost",
)


def flatten(data):
    """Stable, named numeric fields. No object dtype or executable metadata."""
    fields = {}

    def add(path, x):
        if isinstance(x, tuple) and hasattr(x, "_fields"):
            x = x._asdict()
        if isinstance(x, dict):
            for name, v in x.items():
                verify(name.isidentifier(), "invalid field name")
                add(path + "." + name if path else name, v)
        else:
            a = np.asarray(x)
            verify(a.dtype.kind in "biuf" and np.isfinite(a).all(), path)
            fields[path] = a

    add("", data)
    return fields


def classes():
    from . import compact_prepare as cp

    return {
        "site": cp.Site,
        "site.water": cp.w.WaterConfig,
        "site.water.tables": cp.hy.MineralCWRRTables,
        "site.heat": cp.t.CompactHeatStatic,
        "site.surface": cp.s.CompactSurfaceStatic,
        "site.exchange": cp.x.ExchangeTemplate,
        "site.exchange.parameters.lai_light": cp.df.DiffucoLAILightTable,
        "site.geometry": cp.c.CarbonGeometry,
        "column": cp.Column,
        "column.plant": cp.c.CompactCarbonState,
        "column.fast": cp.Fast,
        "column.fast.soil": cp.w.WaterState,
        "column.fast.soil.soil": cp.Soil,
        "column.fast.thermal": cp.t.CompactHeatState,
        "column.fast.surface": cp.s.CompactSurfaceState,
    }


def rebuild(fields):
    """Only reconstruct the known column types at their expected locations."""
    records = classes()
    values = {}
    for key, a in fields.items():
        target = values
        *path, name = key.split(".")
        for k in path:
            target = target.setdefault(k, {})
        verify(name not in target and a.dtype.kind in "biuf" and np.isfinite(a).all(), key)
        target[name] = a

    def fold(k, x):
        if not isinstance(x, dict):
            return x
        children = {name: fold(k + "." + name, v) for name, v in x.items()}
        if k in ("site.snow", "site.exchange.parameters", "site.aeration"):
            return children
        verify(k in records and set(children) == set(records[k]._fields), k)
        return records[k](**children)

    return {k: fold(k, v) for k, v in values.items()}


def read_npz(path, digest):
    checked(path, digest)
    with np.load(path, allow_pickle=False) as z:
        verify(len(set(z.files)) == len(z.files), "duplicate arrays")
        return dict(z)


def save_npz(path, fields):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **fields)
    return sha(path.read_bytes())


def load(folder, ident, physics, *, learned=False):
    """Return the complete arguments of compact_model.integrate and provenance."""
    raw = (folder / "case.json").read_bytes()
    meta = json.loads(raw)
    m = meta["bundle"]
    verify(meta["format"] == 1 and m["physics"] == physics and m["package"] == ident["source_sha256"], "case physics")
    values = rebuild(read_npz(folder / "initial.npz", meta["initial"]))
    verify(set(values) == {"column", "site", "params"}, "case fields")
    site, state, params = values["site"], values["column"], values["params"]
    np.testing.assert_array_equal(params, m["start"]["parameter_readback"])
    verify(params.shape == (4,) and int(state.clock) == m["start"]["initial_clock"], "initial state")
    key = {k: m[k] for k in ("physics", "deck", "config", "start")}
    checked(folder / "weather/run.json", meta["weather"])
    days, _, tide, met = driver.load(folder / "weather", key)
    np.testing.assert_array_equal(site.tide, tide)
    p = norm = None
    if learned:
        verify(m["mode"] in ("direct", "feedback"), "missing decoder")
        p, norm = restore_weights(folder / "weights.npz", m["weights"], m["mode"] == "feedback", seed=m["seed"])
    origin = dict(
        case=sha(raw),
        initial=meta["initial"],
        weather=meta["weather"],
        forcing=met["forcing"],
        bundle=m,
        mode=m["name"] if learned else "control",
    )
    return (site, state, params, days, p, norm), origin, met


def export(args):
    t, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    from .compact_prepare import initialize

    record = identity(args)
    m, packet, deck, key = driver.bundle_inputs(args.root, args.bundle, ident, record["physics"])
    days, salt, tide, met = driver.load(args.weather, key)
    dest = args.output
    dest.mkdir(exist_ok=False, parents=True)
    _, ctx, checks = prepare(args.root, dest, m["start"], deck, 1.0)
    site, state, params = initialize(ctx, packet, m["start"], salt, tide)
    verify(m["mode"] in ("direct", "control", "feedback"), "unsupported decoder type")
    learned = m["mode"] != "control"
    if learned:
        (dest / "weights.npz").write_bytes(checked(args.bundle / "weights.npz", m["weights"]))
    fields = flatten(dict(site=site, column=state, params=params))
    initial = save_npz(dest / "initial.npz", fields)
    folder = dest / "weather"
    folder.mkdir()
    weather = (args.weather / "run.json").read_bytes()
    (folder / "run.json").write_bytes(weather)
    (folder / "atmosphere.npz").write_bytes(checked(args.weather / "atmosphere.npz", met["forcing"]))
    case = dict(
        format=1,
        initial=initial,
        weather=sha(weather),
        bundle=m,
        native_manifest=sha((args.bundle / "manifest.json").read_bytes()),
        checks=checks,
        source=scripts(SOURCES),
        runtime=ident,
        **record,
    )
    write(dest / "case.json", case)
    readback, _, _ = load(dest, ident, record["physics"], learned=learned)
    jax.tree.map(np.testing.assert_array_equal, (site, state, params, days), readback[:4])
    info = dict(
        case=sha((dest / "case.json").read_bytes()),
        fields=len(fields),
        days=len(days.new_year),
        cpu_s=process_time() - cpu,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(dest / "export.json", info)
    print(m["site_code"], info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "bundle", "weather", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=10)
    export(parser.parse_args())
