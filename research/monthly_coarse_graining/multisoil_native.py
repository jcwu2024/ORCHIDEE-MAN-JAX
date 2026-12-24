"""D5. Unmodified JAX physics from the cold start, one audited year at a time.

The parent only reloads trusted locally written packets in its own output tree.
The child starts a new executable before the next batch of years to bound JAX
memory. No compact state, forecast or historical checkpoint enters this run.
"""

import json
import pickle
import subprocess
import sys
from time import perf_counter, process_time

import numpy as np

from . import bridge_cold_native as native
from . import hybrid_run
from . import multisoil_common as common
from .delivery_capture import SLOW, digest_state, prepare, sha, transition, verify
from .fit_horizon import write
from .fit_water import scripts
from .memory_inputs import runtime

SOURCES = (
    *hybrid_run.SOURCES,
    "native_return",
    "bridge_cold_native",
    "teacher50_store",
    "teacher50_inventory",
    "multisoil_native",
    "multisoil_common",
    "paired_cost",
)


def simulate(args, proof, deck, folder, previous, year):
    import jax

    from jax_orchidee.driver import orchestration as d

    from .hybrid_run import FIELDS, audit, daily, later, schedule, source_year
    from .native_return import effective

    t0, c0 = perf_counter(), process_time()
    folder.mkdir(exist_ok=False)
    config, context, checks = prepare(args.root, folder, dict(proof, year=year), deck, 1.0)
    params, arjv = proof["parameter_readback"], proof["arjv"]
    clock = (year - 1961) * 17520
    info = dict(year=year, initial_clock=clock, before=effective(context, params, arjv), **checks)
    if year == 1961:
        verify(previous is None, "no predecessor permitted")
        result, info["cold"] = native.first_day(config, context, folder)
        initial = info["cold"]["initial_carbon"]
    else:
        verify(1962 <= year <= 2010 and int(previous.source_clock_runtime.last_applied_istp) == clock, "year handoff")
        initial = float(np.asarray(previous.fields_by_component[SLOW]["biomass"])[0, 13].sum())
        result = transition(config, context, previous, year, 1)
        verify(result.ready_for_day_end_state, "native restart")
    context, state = result.prepared_context, result.day_end_state
    jax.block_until_ready(state.fields_by_component)
    verify(int(state.source_clock_runtime.last_applied_istp) == clock + 48 and int(state.tstep) == 47, "day-one clock")
    row = np.asarray(daily(result))
    info.update(
        first_sha=native.packet(folder / "day1.pkl", state),
        after=effective(context, params, arjv),
        **source_year(args.root, context, year, clock),
    )
    info.update(first=dict(zip(FIELDS, row.tolist(), strict=True)), initial=initial, day1_wall_s=perf_counter() - t0)
    info.update(first_audit=audit(row[None], initial))
    write(folder / "first.json", info)
    print("native first", year, info["first"], info["day1_wall_s"], flush=True)
    # Exactly the established native_return control path with all four scales 1,
    # no learned component, no teacher and the complete native state.
    parts = schedule([365], 28)[0]
    state, extra = later(config, context, state, year, parts, None, None, info)
    days = np.vstack((row, extra))
    verify(days.shape == (365, len(FIELDS)) and int(state.tstep) == 17519, "days")
    verify(not d.driver_year_handoff_state_gaps(state), "handoff")
    end = int(state.source_clock_runtime.last_applied_istp)
    verify(end == clock + 17520, "annual clock")
    info.update(audit(days, initial))
    soil = state.fields_by_component["hydrol_previous_step_state"]
    np.testing.assert_array_equal(np.ravel(soil["njsc"]), [common.scope(args.site)])
    info.update(njsc=common.scope(args.site), site=args.site, final_state=digest_state(state))
    path = folder / "days.npy"
    np.save(path, days, allow_pickle=False)
    np.testing.assert_array_equal(np.load(path, allow_pickle=False), days)
    info.update(
        last_clock=end,
        fields=list(FIELDS),
        daily=sha(path.read_bytes()),
        final=native.packet(folder / "final.pkl", state),
        wall_s=perf_counter() - t0,
        cpu_s=process_time() - c0,
    )
    write(folder / "year.json", info)
    print("native end", year, info["endpoint"], info["closure"], info["wall_s"], flush=True)
    return state, sha((folder / "year.json").read_bytes())


def previous_state(output, year, pin, site):
    folder = output / str(year)
    meta = (folder / "year.json").read_bytes()
    verify(sha(meta) == pin, "predecessor receipt")
    prev = json.loads(meta)
    raw = (folder / "final.pkl").read_bytes()
    verify(prev["site"] == site and prev["year"] == year and sha(raw) == prev["final"], "local restart")
    state = pickle.loads(raw)
    verify(
        int(state.tstep) == 17519
        and int(state.source_clock_runtime.last_applied_istp) == (year - 1960) * 17520
        and digest_state(state) == prev["final_state"],
        "restart state",
    )
    return state


def worker(args):
    proc, ident = runtime(args)
    folder = args.output
    record = json.loads((folder / "inputs.json").read_bytes())
    verify(record["source"] == scripts(SOURCES) and ident == record["runtime"], "worker identity")
    proof, deck = common.paper(args.root, args.site)
    verify(proof == json.loads((folder / "paper.json").read_bytes()), "site inputs")
    year = args.worker
    state = None if year == 1961 else previous_state(folder, year - 1, args.previous, args.site)
    for y in range(year, min(year + args.chunk, args.through + 1)):
        state, pin = simulate(args, proof, deck, folder / str(y), state, y)
        write(
            folder / str(y) / "link.json",
            dict(
                year=y,
                previous=args.previous,
                annual=pin,
                peak_mib=proc.memory_info().peak_wset / 2**20,
                cpu_s=process_time(),
            ),
        )
        args.previous = pin
        if proc.memory_info().rss > args.recycle_gib * 2**30:
            break


def run(args, r):
    proof, _ = common.paper(args.root, args.site)
    r.update(paper=proof, years={}, last_clock=0, child_cpu_s=0.0, child_peak_mib=0.0)
    write(args.output / "paper.json", proof)
    start = 1961
    previous = "-"
    while start <= args.through:
        t = perf_counter()
        command = [
            sys.executable,
            "-B",
            "-u",
            "-m",
            __spec__.name,
            *sys.argv[1:],
            "--worker",
            str(start),
            "--previous",
            previous,
        ]
        subprocess.run(command, check=True)
        end = start
        for y in range(start, min(start + args.chunk, args.through + 1)):
            folder = args.output / str(y)
            if not folder.exists():
                break
            link = json.loads((folder / "link.json").read_bytes())
            raw = (folder / "year.json").read_bytes()
            verify(link["annual"] == sha(raw) and link["previous"] == previous and link["year"] == y, "handoff")
            annual = json.loads(raw)
            verify(
                annual["deck_sha256"] == proof["deck"]
                and annual["parameters"] == proof["parameter_readback"]
                and annual["arjv"] == proof["arjv"]
                and annual["site"] == args.site
                and annual["njsc"] == r["njsc"]
                and annual["initial_clock"] == r["last_clock"]
                and annual["last_clock"] == (y - 1960) * 17520,
                "annual identity",
            )
            r["last_clock"] = annual["last_clock"]
            for file, field in (("final.pkl", "final"), ("day1.pkl", "first_sha"), ("days.npy", "daily")):
                verify(sha((folder / file).read_bytes()) == annual[field], "file identity")
            r["child_peak_mib"] = max(r["child_peak_mib"], link["peak_mib"])
            previous = r["years"][str(y)] = link["annual"]
            end = y + 1
        verify(end > start, "worker did not complete a year")
        r["child_cpu_s"] += link["cpu_s"]
        print(args.site, "through", end - 1, "block wall_s", perf_counter() - t, flush=True)
        write(args.output / "progress.json", r)
        start = end
    verify(r["last_clock"] == (args.through - 1960) * 17520, "native terminal clock")


if __name__ == "__main__":
    parser = common.parser(__doc__)
    parser.add_argument("--through", type=int, default=2010, choices=range(1961, 2011))
    parser.add_argument("--chunk", type=int, default=3, choices=range(1, 7))
    parser.add_argument("--recycle-gib", type=float, default=4.4)
    parser.add_argument("--worker", type=int, choices=range(1961, 2011), help="internal continuation")
    parser.add_argument("--previous", default="-")
    args = parser.parse_args()
    if args.worker:
        verify(
            args.output.resolve().parent == common.station(args.root, args.site).resolve()
            and args.output.name.startswith("native-"),
            "trusted outputs only",
        )
        worker(args)
    else:
        common.job(args, "native", SOURCES, run)
