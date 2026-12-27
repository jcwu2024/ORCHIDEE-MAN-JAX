"""Check recoverable years of a stopped D9 job. Never deserialize a checkpoint.

No completed-trajectory marker, evaluation result, or training input is
produced. Only completed annual directories in the separate prefixes tree
are checked. The partial year on the cluster must remain untouched.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import atlas_collect as collect
from . import atlas_consumption as paid
from . import atlas_data as data
from . import atlas_plan as plan
from . import atlas_return as back
from .delivery_capture import sha, verify

JOBS = (17731122, 17731256, 17733188)


def transport(path, pin):
    raw = (path / "transport.sha256").read_bytes()
    verify(sha(raw) == pin, "transfer receipt changed")
    members = {p.relative_to(path).as_posix(): p for p in path.rglob("*") if p.is_file()}
    del members["transport.sha256"]
    for line in raw.decode("ascii").splitlines():
        token, name = line.split("  ", 1)
        verify(name in members and members[name].resolve() == members[name], "duplicate or unknown file")
        f = members.pop(name)
        verify(f.stat().st_size < 2**21 and sha(f.read_bytes()) == token, "damaged annual file " + name)
    verify(not members, "unverified files")


def annual(path, job, forcing, years):
    verify(0 < len(years) < 50 and years == list(range(1961, years[-1] + 1)), "not a continuous prefix")
    prev, initial = "-", 0.0
    tokens = {}
    for year in years:
        folder = path / str(year)
        prev, row, _ = back.restart.validate(folder, job["paper"], year, prev, job["njsc"])
        verify(row["fields"] == list(back.h.FIELDS) and row["forcing_sha256"] == forcing[str(year)], "forcing")
        daily = np.load(folder / "days.npy", allow_pickle=False)
        verify(daily.dtype == np.float64 and daily.shape == (365, 10), "annual outputs")
        np.testing.assert_allclose(row["initial"], initial, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(daily[0], [row["first"][k] for k in back.h.FIELDS])
        back.h.audit(daily, initial)
        initial = daily[-1, 6]
        tokens[str(year)] = prev
    return tokens, row["final"]


def check(root, ix, pin):
    data.active(root)
    home = root / data.OUT / "remote"
    path = home / "prefixes" / f"native-{ix:02}"
    matches = []
    for file in (home / "slurm").glob("*/*.sacct"):
        for r in paid.rows(file.read_text("ascii"), JOBS):
            if r["index"] == ix:
                paid.inputs(file)
                matches.append((r, sha(file.read_bytes())))
    (task,) = matches
    t, receipt = task
    verify(t["state"] in ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"), "not a stopped allocation")
    verify(not (home / (path.name + ".checked.json")).exists(), "full return already recorded")
    transport(path, pin)
    r = json.loads((path / "inputs.json").read_bytes())
    m = json.loads(plan.meta.checked(home / "set2/plan.json", back.PLAN))
    s = t["site"]
    job = m["stations"][s]
    alloc = r["allocation"]
    verify(
        r["job"] == job
        and job["index"] == ix
        and job["paper"] == back.papers(root, s, linux=True)
        and r["site"] == s
        and r["mode"] == "full"
        and alloc["SLURM_ARRAY_JOB_ID"] + "_" + alloc["SLURM_ARRAY_TASK_ID"] == t["task"]
        and alloc["SLURM_CPUS_PER_TASK"] == "1"
        and r["plan"] == back.PLAN
        and r["commit"] == m["commit"] == back.REV
        and r["protocol"] == m["protocol"] == plan.PROTOCOL
        and m["split"] == plan.SPLIT_SHA
        and r["physics"] == plan.meta.TREE
        and r["source"] == m["source"] == back.common.scripts(back.remote.SOURCES),
        "wrong allocation or version",
    )
    years = sorted(int(p.name) for p in path.iterdir() if p.is_dir())
    chain, state = annual(path, job, m["forcing"], years)
    if ix in (2, 3):
        verify(years == [1961] and chain["1961"] == collect.unit.CONTROL[ix][1], "bridge year")
    else:
        collect.identity(r, ix, 0)
        progress = json.loads((path / "progress.json").read_bytes())
        verify(
            all(progress[k] == v for k, v in r.items())
            and progress["years"] == chain
            and progress["last_clock"] == len(chain) * 17520,
            "progress and returned years differ",
        )
    report = dict(
        recovery_only=True,
        task=t,
        sacct=receipt,
        site=s,
        protocol=plan.PROTOCOL,
        physics=plan.meta.TREE,
        transport=pin,
        source=sha(Path(__file__).read_bytes()),
        first=1961,
        through=years[-1],
        next_year=years[-1] + 1,
        last_clock=len(years) * 17520,
        annual=chain,
        final_state=state,
    )
    dest = path.with_suffix(".recovery.json")
    with dest.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(t["task"], s, t["state"], years[-1], state, sha(dest.read_bytes()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--index", type=int, choices=(2, 3, 17, 33), required=True)
    p.add_argument("--pin", required=True)
    a = p.parse_args()
    check(a.root.resolve(), a.index, a.pin)
