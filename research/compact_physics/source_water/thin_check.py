"""Exit-only replay of each water warning, using inputs taken from the local subroutine.

Replay the emitted Fortran twice and the parent JAX kernels twice. The external
calculation is never fed back. This script does not run the station integrator.
"""

import argparse
import importlib.util
import os
import platform
import re
from pathlib import Path

import jax
import numpy as np

from research.compact_physics.renewal import records, snow_loss
from research.compact_physics.source_water import evidence, worker
from research.monthly_coarse_graining.delivery_capture import sha, verify

REPLAY = "8fac5fd91a4a6670ba7f0033636521d7557cd46147148439b7acedd755ece2cd"
GUARD = "10b7672de8478482a5a7d29a40f0ef8d49721e70d81dac4db9993033e5987e88"
CONTRACT = "8d76074073f064d780d6306cd9f8ae17404c415abfd0ba66da441174efe19ae9"
SNOW = ("snowdz", "snowliq", "snowrho", "snowtemp")
GONE_IN = (*SNOW, "snowheat", "pgflux", "soilflxresid", "grndflux")
GONE_OUT = (*SNOW, "grndflux", "snowmelt")


def taps(values):
    for i, k in enumerate(values["clock"]):
        row = {key[5:]: v[i] for key, v in values.items() if key.startswith("gone_")}
        row["snow_balance"] = values["snow_balance"][i]
        verify(row["in_snowmelt"] == 0 and abs(row["snow_balance"]) >= 1e-8, "wrong local trigger")
        yield k, row


def all_snow(replay, bin_dir, obs):
    samples = list(taps(obs))
    lines = [replay.line(*(x["in_" + name] for name in GONE_IN)) for _, x in samples]
    n = len(lines)
    source = replay.scalar(bin_dir, "thin", str(n) + "\n" + "".join(lines), n, 15)
    for (k, x), y in zip(samples, source, strict=True):
        target = np.hstack([np.ravel(x["out_" + name]) for name in GONE_OUT])
        repeat = snow_loss.repeat_gone(x)
        yield dict(
            k=k,
            **repeat["gone"],
            full_repeat=repeat["repeat"]["bits_different"],
            full_changed=repeat["shared"]["bits_different"],
            full_difference=repeat["shared"]["max_abs"],
            compact=x["snow_balance"],
            fortran=y[-1],
            melt=y[-2],
            gap=y[-1] - x["snow_balance"],
            peak_delta=abs(y[:-1] - target).max(),
            changed=int((y[:-1] != target).sum()),
        )


def all_soil(replay, bin_dir, tab, x):
    n = len(x["clock"])
    f = replay.fortran(bin_dir, tab, x)
    j = replay.full(tab, x, range(n))
    z, q = replay.dense(x)
    for i, k in enumerate(x["clock"]):
        soil = x["soil_balance"][i]
        yield dict(
            k=k,
            compact=soil,
            fortran=f["remaining"][i],
            full=j["remaining"][i],
            gap=f["remaining"][i] - soil,
            full_gap=j["remaining"][i] - soil,
            implicit=f["implicit"][i],
            dense_implicit=q[i],
            before=f["init_drain"][i],
            after=f["corrected"][i],
            delta=f["check_tr"][i],
            full_bin=int(np.count_nonzero(j["bin"][i] != x["bin"][i])),
            fortran_bin=int(np.count_nonzero(f["bin"][i] != x["bin"][i])),
            full_tri=abs(j["tri"][i] - x["tri"][i]).max(),
            fortran_tri=abs(f["tri"][i] - x["tri"][i]).max(),
            dense_tri=abs(z[i] - x["tri"][i]).max(),
        )


def main(code_dir, label, pins):
    home = worker.HOME
    tool = code_dir / "replay.py"
    base = home / "local-01"
    verify(
        re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0])
        and not os.environ.get("SLURM_JOB_ID")
        and len(os.sched_getaffinity(0)) == 1
        and jax.config.x64_enabled
        and jax.default_backend() == "cpu"
        and base.resolve() == base
        and tool.resolve() == tool
        and sha(tool.read_bytes()) == REPLAY,
        "replay environment",
    )
    spec = importlib.util.spec_from_file_location("local_replay", tool)
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    verify(all(sha((base / (k + ".f90")).read_bytes()) == v for k, v in replay.SOURCE.items()), "source")
    pilot = label == "sentinel-01"
    verify(label in ("guard-01", "sentinel-01") and len(pins) == (1 if pilot else 2), "guard ranks")
    prev = "pilot-01" if pilot else "nine-01"
    claimed = {}
    for rank, pin in enumerate(pins):
        receipt = records.data(home / label / f"read-{rank}.json", pin)
        verify(
            receipt["rank"] == rank
            and not receipt["release"]
            and receipt["script"] == GUARD
            and receipt["guard"] == CONTRACT
            and receipt["label"] == label
            and receipt["base"] == prev
            and not claimed.keys() & receipt["verified"].keys(),
            "guard receipt",
        )
        claimed.update(receipt["verified"])
    cases = worker.inputs()
    keys = (evidence.GROUPS[0][1], evidence.GROUPS[-1][-1]) if pilot else evidence.WATER
    verify(set(claimed) == set(keys) | ({evidence.PILOT[0]} if pilot else set()), "incomplete source coverage")
    out = dict(
        label=label,
        tickets=pins,
        execution=replay.EXEC,
        worker=sha(Path(__file__).read_bytes()),
        source=replay.SOURCE,
        replay=REPLAY,
        release=False,
        limits="local reset or mineral system from the post-infiltration input and received tables only",
        results={},
    )
    for key in keys:
        part = Path(cases[key]["role"]) / key
        checked, first = home / label / part, home / prev / part
        event = records.data(checked / "check.json", claimed[key])
        prior, token = records.read(first, replay.EXEC, key, prev.split("-")[0], tables=False)
        verify(
            event["key"] == key
            and event["script"] == GUARD
            and event["guard"] == CONTRACT
            and event["no_change"]
            and event["ok"]
            and event["prior_pin"] == token
            and prior["prior"] == cases[key]
            and not event["release"],
            "unmatched controls",
        )
        x = records.load(first, prior, "events")
        aux = records.load(checked, event, "events")
        for name in ("clock", "snow_balance", "soil_balance"):
            np.testing.assert_array_equal(aux[name], x[name])
        if key in evidence.GROUPS[0]:
            rows = list(all_snow(replay, base, aux))
            kind = "snow"
        else:
            tab = records.load(first, prior, "tables")
            verify(np.all(abs(x["soil_balance"]) >= 1e-8), "unrecognized trigger")
            rows = list(all_soil(replay, base, tab, x))
            kind = "soil"
        out["results"][key] = dict(prior=token, added=claimed[key], kind=kind, rows=rows)
        print(key, kind, len(rows), max(abs(z["gap"]) for z in rows))
    print("source receipts", records.write(base / ("all-" + label + ".json"), records.encode(out)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("local", type=Path)
    cli.add_argument("label")
    cli.add_argument("pins", nargs="+")
    args = cli.parse_args()
    main(args.local, args.label, args.pins)
