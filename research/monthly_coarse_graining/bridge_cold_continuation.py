"""Continue only this study's own 1961–62 native control, one calendar year per process.

The predecessor is always the complete live state of the same control.
No hybrid results, teacher labels or historical C108 checkpoint are inputs.
Local pickle files must be trusted independently of their integrity hashes.
"""

import argparse
import json
import pickle
from pathlib import Path
from time import perf_counter, process_time

from . import bridge_cold_input as inputs
from . import bridge_cold_native as native
from . import hybrid_run
from .delivery_capture import digest_state, sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .hybrid_inputs import checked
from .memory_inputs import runtime


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output", "cache", "origin"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--site", choices=native.SITES, required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.set_defaults(vcmax_scale=1.0)
    return parser.parse_args(argv)


def contract_for(site, seal):
    return dict(
        origin=seal,
        site=site,
        physics=native.PHYSICS,
        mode="control",
        vcmax_scale=1.0,
        block=28,
        weather=inputs.WEATHER[site],
        source=scripts((*hybrid_run.SOURCES, "bridge_cold_native", "bridge_cold_input", "bridge_cold_continuation")),
    )


def predecessor(folder, year, contract, metadata=None):
    if year == 1962:
        verify(
            metadata is not None
            and metadata["inputs"]["site"] == contract["site"]
            and set(metadata["years"]) == {"1961", "1962"},
            "origin",
        )
        meta = metadata["years"]["1962"]
        y = json.loads(checked(folder / "year.json", meta))
        packet = y["final"]
        last_state = None
    else:
        seal = json.loads((folder / "complete.json").read_bytes())["report"]
        report = json.loads(checked(folder / "receipt.json", seal))
        meta = report["annual"]
        y = json.loads(checked(folder / "year.json", meta))
        verify(y["contract"] == contract and y["days"] == 365, "control lineage")
        packet, last_state = y["restart_sha256"], y["last_state"]
    verify(y["year"] == year and y["last_clock"] == (year - 1960) * 17520, "previous clock")
    state = pickle.loads(checked(folder / "final.pkl", packet))
    verify(
        int(state.tstep) == 17519 and int(state.source_clock_runtime.last_applied_istp) == y["last_clock"],
        "complete checkpoint",
    )
    if last_state is not None:
        verify(digest_state(state) == last_state, "state digest")
    return state, packet, meta


def run(args):
    t, c = perf_counter(), process_time()
    year = args.year
    verify(1963 <= year <= 2010 and args.vcmax_scale == 1.0, "continuation scope")
    folder = args.output / str(year)
    verify(not folder.exists(), "new annual output required")
    proc, ident = runtime(args)
    record = identity(args)
    seal = json.loads((args.origin / "complete.json").read_bytes())["report"]
    n = json.loads(checked(args.origin / "run.json", seal))
    verify(n["physics"] == record["physics"] == native.PHYSICS and n["runtime"] == ident, "runtime")
    proof, deck = native.inputs(args.root, args.site, ident)
    verify(proof == n["inputs"], "site and parameters")
    contract = contract_for(args.site, seal)
    weather = json.loads(checked(args.root / inputs.OLD / args.site / "run.json", contract["weather"]))["years"][
        year - 1963
    ]
    prev = (args.origin if year == 1963 else args.output) / str(year - 1)
    state, packet, meta = predecessor(prev, year - 1, contract, n)
    args.output.mkdir(parents=True, exist_ok=year > 1963)
    manifest = {"start": dict(proof, year=1961)}
    parts = hybrid_run.schedule([365], 28)[0]
    _, y = hybrid_run.simulate(
        args, folder, state, manifest, year, 365, (year - 1961) * 17520, deck, parts, None, None, contract, packet
    )
    verify(
        y["deck_sha256"] == proof["deck"]
        and y["parameters"] == proof["parameter_readback"]
        and y["arjv"] == proof["arjv"],
        "annual inputs",
    )
    verify(
        all(y[k] == weather[k] for k in ("year", "days", "forcing_sha256", "first_forcing", "co2")), "annual weather"
    )
    checked(folder / "final.pkl", y["restart_sha256"])
    checked(folder / "days.jsonl", y["daily_sha256"])
    record.update(
        runtime=ident,
        prior_annual=meta,
        annual=sha((folder / "year.json").read_bytes()),
        wall_s=perf_counter() - t,
        cpu_s=process_time() - c,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(folder / "receipt.json", record)
    write(folder / "complete.json", dict(report=sha((folder / "receipt.json").read_bytes())))
    print("verified", args.site, year, record["wall_s"], record["peak_mib"], flush=True)


if __name__ == "__main__":
    run(options())
