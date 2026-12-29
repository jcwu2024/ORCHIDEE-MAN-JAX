"""Bounded recovery for a stopped allocation, using its original checked-out numerical code.

No submission, wait loop, deletion or registry changes here. The only launch
choices are missing entries from two specific batches. A physical rejection
is a result and cannot be selected. Only a shared-node resource failure or a
worker that stopped short can create additional work.
"""

import os
import platform
import re
import sys
from pathlib import Path

from research.compact_physics.renewal import campaign, cohort, records, schedule
from research.monthly_coarse_graining.delivery_capture import verify

PROBES = "d56b3695e588e4f37d7ff1bf4ce1fd8f4bfab0c6"
WINDOW = "bd1f84f5380591daf47703168c04f5eeff86bf42"
PILOT = "e2ceb6d7860787db161e70f3f06b768b6792b9d7406a31730554efa5259244a3"
SAMPLE = "a5f673532c434a5370b30a2778a761a53f60c939e8830c55031391c11b99b9d3"
PARENT = {"probes-02": ("probes-01", "17784817", PROBES, PILOT), "window-02": ("window-01", "17788649", WINDOW, SAMPLE)}
ARMS = ("snow319", "snow329", "leaf221", "full-shift089", "late")


def windows(keys, ranks, seconds, charged):
    verify(0 < len(keys) == len(set(keys)) and set(keys) <= set(ARMS), "unknown native case")
    verify(1 <= ranks <= min(len(keys), 4) and 600 <= seconds <= 8400, "resource expansion")
    verify(0 <= charged <= schedule.BUDGET - ranks * seconds, "whole study")
    return dict(
        label="window-02",
        scope="window",
        code=WINDOW,
        preflight=SAMPLE,
        keys=list(keys),
        ranks=ranks,
        per_node=ranks,
        seconds=seconds,
        charged_or_reserved_before=charged,
        maximum_core_seconds=ranks * seconds,
        release=False,
    )


def room(root, candidates, roles, read):
    """Allow only stopped or unstarted cases. Report and isolate exceptions."""
    selected = []
    for k in candidates:
        path = root / roles[k] / k if roles else root / k
        verify(path.resolve() == path and not path.is_symlink(), "unsafe recovery origin")
        verify(not (path / "receipt").is_symlink() and not (path / "run.json").is_symlink(), "aliased original")
        if (path / "receipt").is_file():
            # Only an allocation pause is safe to resume without a code change.
            state = read(path, k)
            if state == "short":
                selected.append(k)
            elif state == "error":
                print("isolated", k, "recorded execution error", flush=True)
            else:
                verify(state in ("complete", "physical_exit"), "unrecognized status")
        elif (path / "run.json").exists():
            print("isolated", k, "unsealed journal", flush=True)
        else:
            selected.append(k)
    return selected


def check_case(spec, parent, job):
    code = spec["code"]
    if code == PROBES:
        keys = cohort.order("probes")
        roles = {k: "train" for k in keys}

        def read(path, key):
            row, _ = records.read(path, code, key, "probes", tables=False)
            verify(row["job"] == job and row["label"] == parent.name, "wrong panel origin")
            return row["status"]
    else:
        from research.compact_physics.renewal import confirm

        keys = ARMS
        roles = None

        def read(path, key):
            row, _ = confirm.check(path, code, key)
            verify(row["job"] == job, "wrong window origin")
            return "complete"

    eligible = room(parent, keys, roles, read)
    verify(set(spec["keys"]) <= set(eligible), "already resolved")
    print("missing", eligible, "requested", spec["keys"], flush=True)


def preflight(code):
    if code == WINDOW:
        from research.compact_physics.renewal import confirm

        pilot = campaign.BASE / "window-test-01"
        prior = records.data(campaign.BASE / "proof-window-01.json", SAMPLE)
        verify(prior == confirm.preflight(pilot, WINDOW), "changed window sample")
    else:
        pilot = campaign.BASE / "pilot-04"
        meta = records.data(pilot / "pilot.json", PILOT)
        case = cohort.order("pilot")[0]
        m, p = campaign.verify_site(pilot / "train" / case, code, case, "pilot")
        verify(meta["receipt"] == p and m["witness"]["unchanged"] and not meta["release"], "pilot")
    print("proof", code, flush=True)
    return pilot


def entry(mode, label, token, n, limit, key=None):
    prior, origin, code, proof = PARENT[label]
    root = campaign.BASE
    parent = root / prior
    spec = records.data(root / ("ticket-" + label + ".json"), token)
    before = spec["charged_or_reserved_before"]
    if label == "window-02":
        verify(spec == windows(spec["keys"], n, limit, before), "native ticket")
    else:
        schedule.validate(spec)
    verify(
        spec["code"] == code
        and spec["label"] == label
        and spec["preflight"] == proof
        and n == spec["ranks"] == spec["per_node"]
        and spec["seconds"] == limit,
        "ticket mismatch",
    )
    verify(
        Path.cwd() == Path(campaign.__file__).resolve().parents[3]
        and len(os.sched_getaffinity(0)) == 1
        and parent.resolve(strict=True) == parent,
        "execution roots",
    )
    job = os.getenv("SLURM_JOB_ID")
    rank = int(os.getenv("SLURM_PROCID", "0"))
    if mode == "verify":
        verify(not job and re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0]), "free node")
    else:
        verify(
            job
            and job.isdigit()
            and job != origin
            and os.environ["SLURM_JOB_PARTITION"] == "cnall"
            and int(os.environ["SLURM_NTASKS"]) == n
            and 0 <= rank < n,
            "paid resources",
        )
    check_case(spec, parent, origin)
    if mode in ("verify", "probe"):
        preflight(code)
        return
    from research.compact_physics.renewal import confirm

    verify(label == "window-02" and key in spec["keys"][rank::n] and mode in ("run", "read"), "missing native only")
    pilot = preflight(code)
    dest = root / label / key
    verify(dest.resolve() == dest, "new path")
    if mode == "run":
        confirm.run_case(dest, code, key, pilot, before)
    else:
        m, _ = confirm.check(dest, code, key)
        verify(m["job"] == job and m["charged_or_reserved_before"] == before, "job receipt")


if __name__ == "__main__":
    mode, label, token, n, limit, *rest = sys.argv[1:]
    entry(mode, label, token, int(n), int(limit), *rest)
