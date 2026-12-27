"""Check annual D9 overlay identity and read the diagnostic replay without extracting any pickles."""

import argparse
import io
import json
import tarfile
from pathlib import Path, PurePosixPath

import numpy as np

from . import atlas_data as data
from . import atlas_plan as plan
from . import atlas_remote as base
from . import atlas_return as back
from . import atlas_unit as unit
from . import hybrid_run as h
from . import multisoil_common as common
from .delivery_capture import sha, verify
from .fit_horizon import write

SHELL = "0a2e12959d38db9f21276ca0a8d42a187e2a774a45c73f2180dbf2a6de094d54"
OVERLAY = "e2d4732564da4bb846502f89d707a71b7fc1be0ebc5672b7ffdf1720ba3ad4db"


def files(blob, tag):
    result = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r|gz") as t:
        for i, entry in enumerate(t):
            parts = PurePosixPath(entry.name).parts
            verify(
                i < 24
                and 1 <= len(parts) <= 3
                and parts[0] == tag
                and all(back.PART.fullmatch(k) for k in parts)
                and all(k not in (".", "..") for k in parts),
                "bounded sample",
            )
            if entry.isdir():
                continue
            key = "/".join(parts[1:])
            verify(
                entry.isreg() and not entry.issparse() and 0 <= entry.size < 2**21 and key and key not in result,
                "member",
            )
            with t.extractfile(entry) as f:
                result[key] = f.read()
                verify(len(result[key]) == entry.size, "size")
    return result


def identity(record, ix, check):
    year, anchor = unit.bounds(ix, check)
    verify(
        record["first"] == year
        and record["through"] == (year if check else 2010)
        and record["anchor"] == anchor
        and record["overlay"] == OVERLAY
        and record["unit_shell"] == SHELL
        and record["job"]["index"] == ix,
        "unit binding",
    )
    return year, anchor


def test(home, i, num, pin):
    first, previous = unit.bounds(i, num)
    tag = f"unit-check-{i:02}-{num:02}"
    path = home / (tag + ".tar.gz")
    verify(
        num in range(1, 10) and path.stat().st_size < 2**22 and base.digest(path) == pin, "verified single-year probe"
    )
    items = files(path.read_bytes(), tag)
    r = json.loads(items["run.json"])
    year = str(first)
    m = json.loads(plan.meta.checked(home / "set2/plan.json", unit.DECK))
    s = base.SITES[i]
    identity(r, i, num)
    token = sha(items["run.json"])
    verify(
        json.loads(items["complete.json"]) == dict(report=token)
        and r["job"] == m["stations"][s]
        and r["mode"] == "unit-check"
        and r["site"] == s
        and not r["allocation"]
        and r["node"].split(".")[0] in ("ibtest01", "ibtest02", "ibtest03", "ibtest04")
        and r["plan"] == unit.DECK
        and r["physics"] == plan.meta.TREE
        and r["protocol"] == plan.PROTOCOL
        and r["commit"] == back.REV
        and r["source"] == m["source"] == common.scripts(base.SOURCES)
        and set(r["years"]) == {year}
        and r["last_clock"] == (first - 1960) * 17520
        and r["first_error"] <= 1e-8,
        "control receipt",
    )
    rec = items[year + "/year.json"]
    y = json.loads(rec)
    link = json.loads(items[year + "/link.json"])
    job = r["job"]
    base.restart.boundary(y, link, job["paper"], first, sha(rec), previous, job["njsc"])
    verify(sha(rec) == r["years"][year] and y["forcing_sha256"] == m["forcing"][year], "control calendar")
    for k, v in {
        "days.npy": y["daily"],
        "day1.pkl": y["first_sha"],
        "final.pkl": y["final"],
        "used_run.def": job["paper"]["deck"],
    }.items():
        verify(sha(items[year + "/" + k]) == v, "control array or deck")
    obs = np.load(io.BytesIO(items[year + "/days.npy"]), allow_pickle=False)
    verify(obs.shape == (365, 10) and np.isfinite(obs).all() and y["fields"] == list(h.FIELDS), "365 daily rows")
    np.testing.assert_array_equal(obs[0], [y["first"][k] for k in h.FIELDS])
    ledger = h.audit(obs, y["initial"])
    if i == 0:
        p = home / "native-00/1962/days.npy"
        verify(base.digest(p) == unit.PREVIOUS, "original native control")
        original = np.load(p, allow_pickle=False)
        verify(
            np.max(abs(original - obs)) == r["control"] <= 1e-8
            and np.array_equal(np.sign(obs[:, 0]), np.sign(original[:, 0])),
            "cross-host agreement",
        )
    summary = dict(
        tag=tag,
        run=token,
        archive=pin,
        site=s,
        year=first,
        node=r["node"],
        peak_mib=r["child_peak_mib"],
        cpu=r["child_cpu_s"] + r["supervisor"]["cpu_s"],
        wall=r["wall_s"],
        first_error=r["first_error"],
        max_daily=r.get("control"),
        ledger=ledger,
        source=OVERLAY,
    )
    dest = home / (tag + ".checked.json")
    verify(not dest.exists(), "existing control")
    write(dest, summary)
    print(tag, token, summary["cpu"], summary["peak_mib"], summary["max_daily"])


def collect(root, i, pin):
    verify(4 <= i < 40, "new array only")
    tag = f"native-{i:02}"
    path = root / data.OUT / "remote"
    bundle = path / (tag + ".tar.gz")
    verify(base.digest(bundle) == pin and bundle.stat().st_size < 2**29, "bounded incoming archive")
    with tarfile.open(bundle, "r:gz") as arc:
        member = arc.getmember(tag + "/run.json")
        verify(member.isreg() and 0 < member.size < 2**21, "unit manifest")
        with arc.extractfile(member) as f:
            ready = json.load(f)
    identity(ready, i, 0)
    verify(
        ready["allocation"]["SLURM_ARRAY_TASK_ID"] == str(i)
        and ready["allocation"]["SLURM_CPUS_PER_TASK"] == "1"
        and set(ready["headroom"]) == set(ready["years"])
        and all(row[0] >= 20 for row in ready["headroom"].values()),
        "resources",
    )
    back.check(root, tag, pin)
    r, token, _ = back.identity(root, path / tag)
    verify(r == ready, "unit manifest readback")
    print(tag, token, "one year per process")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--check", type=int, choices=range(10), default=0)
    p.add_argument("--archive", action="append", nargs=2, required=True, metavar=("INDEX", "DIGEST"))
    a = p.parse_args()
    data.active(a.root)
    for index, token in a.archive:
        if a.check:
            test(a.root / data.OUT / "remote", int(index), a.check, token)
        else:
            collect(a.root, int(index), token)
