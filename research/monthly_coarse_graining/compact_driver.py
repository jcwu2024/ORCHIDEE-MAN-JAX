"""Prepare a reusable atmosphere from the original DIM2 files, outside all optimizers.

The native source clock is admitted separately for every file, including the
new executable boundary. No teacher trajectory or simulated weather is read.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from .decoder_weather import weather
from .delivery_capture import prepare, sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .hybrid_inputs import checked
from .hybrid_run import check_year, read_start, schedule, source_year
from .memory_inputs import runtime


class Atmosphere(NamedTuple):
    zlev: object
    zlevuv: object
    u: object
    v: object
    qair: object
    temp_air: object
    pb: object
    precip_rain: object
    lwdown: object
    swdown: object
    ccanopy: object


class Days(NamedTuple):
    air: Atmosphere
    met: object
    new_year: object
    end_clock: object


def bundle_inputs(root, bundle, ident, physics):
    """Read only a trusted local package. A SHA cannot make arbitrary pickle safe."""
    from jax_orchidee.driver import orchestration as d

    raw = (bundle / "manifest.json").read_bytes()
    m = json.loads(raw)
    verify(m["format"] == 1 and m["physics"] == physics and m["package"] == ident["source_sha256"], "physics")
    checked(root / "configs/orchidee_man_250919.yaml", m["config"])
    deck = checked(bundle / "used_run.def", m["deck"])
    packet, year, clock, digest = read_start(bundle, m, None, None)
    verify(not d.driver_year_handoff_state_gaps(packet), "incomplete physical restart")
    d.validate_source_clock_packet_cursor(packet, source_istp=clock)
    # The meteorology is independent of the chosen network or parameter values.
    key = dict(physics=physics, deck=m["deck"], config=m["config"], start=m["start"])
    return m, packet, deck, key


def rebind(ctx, previous, year):
    """DIM2 new-native memory handoff, as in orchestration.py 13322–13336."""
    from jax_orchidee.driver import orchestration as d

    setup = d.source_clock_setup_from_config(
        ctx.config_path,
        run_def_path=ctx.run_def_path,
        run_def_values=ctx.run_def_values,
        first_step_bundle=ctx.first_step_bundle,
        reference_run_dir=ctx.reference_run_dir,
        run_mode="new_native_run",
        previous_runtime=previous,
        forcing_year=year,
        restart_from_memory=True,
    )
    verify(int(setup.runtime.last_applied_istp) == int(previous.last_applied_istp), "new year source cursor")
    ctx = d._bind_context_hydrol_tides(ctx, setup)
    verify(not ctx.hydrol_tides, "hydrology text tides are not in the compact domain")
    return d._paper_native_initialization_context(ctx, year=year)


def validate(data, counts, clock):
    schedule(counts, 0)
    n = sum(counts)
    expected = clock + np.arange(1, 48 * n + 1).reshape(n, 48)
    np.testing.assert_array_equal(data["istp"], expected)
    y = np.zeros(n, dtype=bool)
    y[np.cumsum([0] + list(counts[:-1]))] = True
    np.testing.assert_array_equal(data["new_year"], y)
    for key in (*Atmosphere._fields, "precip_snow"):
        a = data[key]
        verify(a.shape == (n, 48) and a.dtype == np.float64 and np.isfinite(a).all(), key)
    for key in ("qair", "precip_rain", "swdown", "lwdown"):
        verify((data[key] >= 0).all(), key)
    for key in ("zlev", "zlevuv", "pb", "ccanopy"):
        verify((data[key] > 0).all(), key)
    verify(not data["precip_snow"].any() and np.min(data["temp_air"]) > 273.15, "warm no-snow forcing")
    verify(data["salinity"].shape == (1,) and data["tide_height"].shape == (1, 584), "mangrove static fields")
    verify(np.isfinite(data["tide_height"]).all() and np.isfinite(data["salinity"]).all(), "mangrove inputs")
    return Days(
        Atmosphere(*(data[k] for k in Atmosphere._fields)),
        weather(dict(data, t2m=data["temp_air"], rain=data["precip_rain"])),
        y,
        expected[:, -1],
    )


def collect(root, ctx, packet, start, counts):
    import jax

    from jax_orchidee.driver import orchestration as d

    previous = packet.source_clock_runtime
    clock = start["initial_clock"]
    years, parts, aux = [], [], {}
    for i, nd in enumerate(counts):
        year = start["year"] + i
        ctx = rebind(ctx, previous, year)
        origin = d._source_clock_setup(ctx).runtime
        fs = source_year(root, ctx, year, clock)
        if i == 0:
            verify(fs["forcing_sha256"] == start["forcing_sha256"], "unexpected first forcing")
        verify(not ctx.diffuco_pft14_static_kwargs["ldq_cdrag_from_gcm"], "GCM drag")
        # Keep the same interpolation, precipitation spreading and solar geometry.
        # Static salinity and all 584 tides enter once at each annual firstcall.
        days = []
        for j in range(nd):
            f = d._paper_compiled_forcing_day(ctx, year=year, start_tstep=j * 48, steps_per_stomate=48)
            verify(f.watchout is None, "watchout")
            for k in ("salinity", "tide_height"):
                v = np.asarray(getattr(f, k))
                a = aux.setdefault(k, v[0].copy())
                verify(np.all(v == a), "varying " + k)
            days.append(f._replace(tide_height=None, salinity=None))
        forcing = jax.tree.map(lambda *x: np.stack(x), *days)
        state = SimpleNamespace(tstep=-1, source_clock_runtime=origin)
        d._validate_compiled_source_clock_series(ctx, state, forcing, whole_days=True)
        check_year(forcing, year, fs["co2"])
        values = {k: np.asarray(getattr(forcing, k)).reshape(nd, 48) for k in (*Atmosphere._fields, "precip_snow")}
        values.update(istp=np.asarray(forcing.source_clock.istp), new_year=np.arange(nd) == 0)
        parts.append(values)
        end = int(values["istp"][-1, -1])
        years.append(dict(year=year, days=nd, first=clock + 1, last=end, **fs))
        previous = replace(origin, last_applied_istp=np.int64(end))
        clock = end
        print("forcing", year, nd, fs["co2"], clock, process_time(), flush=True)
    return {**aux, **{k: np.concatenate([q[k] for q in parts]) for k in parts[0]}}, years


def load(folder, key):
    info = json.loads((folder / "run.json").read_bytes())
    verify(info["format"] == 1 and info["inputs"] == key, "forcing origin")
    path = folder / "atmosphere.npz"
    checked(path, info["forcing"])
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    days = validate(data, info["counts"], key["start"]["initial_clock"])
    offset = 0
    for i, (n, yr) in enumerate(zip(info["counts"], info["years"], strict=True)):
        verify(yr["year"] == key["start"]["year"] + i and yr["days"] == n, "annual index")
        verify(
            yr["first"] == data["istp"][offset, 0] and yr["last"] == data["istp"][offset + n - 1, -1], "annual cursor"
        )
        verify(np.all(days.air.ccanopy[offset : offset + n] == yr["co2"]), "CO2 readback")
        offset += n
    return days, data["salinity"], data["tide_height"], info


def run(args):
    t0, c0 = perf_counter(), process_time()
    proc, ident = runtime(args)
    schedule(args.days, 0)
    record = identity(args)
    m, packet, deck, key = bundle_inputs(args.root, args.bundle, ident, record["physics"])
    args.output.mkdir(parents=True, exist_ok=False)
    _, ctx, checks = prepare(args.root, args.output, m["start"], deck, 1.0)
    prepared = process_time() - c0
    data, years = collect(args.root, ctx, packet, m["start"], args.days)
    validate(data, args.days, m["start"]["initial_clock"])
    path = args.output / "atmosphere.npz"
    np.savez_compressed(path, **data)
    record.update(
        format=1,
        inputs=key,
        counts=args.days,
        years=years,
        runtime=ident,
        forcing=sha(path.read_bytes()),
        source=scripts(("compact_driver", "decoder_weather", "hybrid_inputs", "hybrid_run", "delivery_capture")),
        checks=checks,
        prepare_cpu_s=prepared,
        cpu_s=process_time() - c0,
        wall_s=perf_counter() - t0,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    load(args.output, key)
    print("admitted", m["site_code"], sum(args.days), record["cpu_s"], record["peak_mib"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "bundle", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--days", nargs="+", type=int, default=[365])
    parser.add_argument("--cpu", type=int, default=10)
    run(parser.parse_args())
