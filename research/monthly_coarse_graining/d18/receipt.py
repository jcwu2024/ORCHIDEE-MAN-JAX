"""Close one D18 evidence set offline. No SSH, scheduler or JAX calls."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..d17.split import require, sha
from .audit import read

JOBS = {"r90": ("17875071", 3), "r91": ("17875173", 2)}
STAGES = ["best", "replay", "repair", "later", "trace", "pilot"]
PREVIOUS = {
    "overview": "f455ab4bbabb8fca264e4858fb5389e25b82167fea342bb06dd69643674055b2",
    "training": "b6e2b605b70de47c886d1ea236d82d52721ae7969b5210b8dda717b690f06837",
}


def cost(root):
    records = []
    for rev, (job, hours) in JOBS.items():
        base = root / "evidence"
        start = read(base / f"account-{rev}-open.json")
        stop = read(base / f"account-{rev}-close.json")
        deployment = read(root / "deploy" / rev / "registration.json")
        ledger = read(root / "ledger" / (rev + "-end.json"))
        opened, closed, registration = start["item"], stop["item"], deployment["release"]
        # The job record stores a revision key. The deployment stores the full release object.
        require(
            closed["release"] == opened["release"] == registration["rev"] == rev
            and registration["commit"] == ledger["commit"]
            and registration["source_sha256"] == ledger["bundle"]
            and deployment["registry_after"] == start["prior"]
            and start["sha256"] == stop["prior"]
            and ledger["close"].split() == [rev, job, "close", stop["sha256"]],
            "job deployment",
        )
        grant = closed["grant"]
        rec = closed["closed"]
        require(
            rec == read(base / f"{rev}-{job}.close.json")
            and closed["remaining_submissions"] == 0
            and opened["job"] == rec["job"] == closed["job"] == job
            and rec["terminal"]
            and grant == opened["grant"]
            and grant["hours"] == hours
            and not grant["requeue"]
            and grant["single_attempt"]
            and grant["partition"] == "gnall"
            and grant["nodes"] == 1
            and grant["cpu"] == rec["cpu"] == 4
            and grant["gpu"] == rec["gpus"] == 1
            and rec["cwd"] == grant["cwd"] == registration["path"],
            "job or authorization",
        )
        attempt = (root / "deploy" / (rev + ".attempt")).read_text().splitlines()
        require(
            attempt[:2] == [grant["cwd"], grant["command"]] and attempt[-1] == "Submitted batch job " + job, "submit"
        )
        acct = ledger["final"].splitlines()[0].split("|")
        require(
            acct[0] == job
            and acct[2:5] == ["gnall", rec["state"], rec["exit"]]
            and int(acct[8]) == rec["seconds"]
            and acct[9] == "billing=4,cpu=4,gres/gpu=1,node=1"
            and acct[11] == f"{hours:02}:00:00"
            and acct[12] == grant["cwd"]
            and 0 < rec["seconds"] <= 3600 * hours,
            "sacct",
        )
        with (base / f"{rev}-{job}.stages").open() as f:
            phases = list(csv.DictReader(f, delimiter="\t"))
        require(
            [d["stage"] for d in phases] == STAGES and [d["stage"] for d in phases if int(d["exit"])] == rec["missing"],
            "missing results",
        )
        seconds = {d["stage"]: int(d["utc_end"]) - int(d["utc_start"]) for d in phases}
        require(all(t >= 0 for t in seconds.values()) and sum(seconds.values()) <= rec["seconds"], "timing")
        require(
            (rev == "r90" and rec["state"] == "FAILED" and rec["missing"] == STAGES)
            or (rev == "r91" and rec["state"] == "COMPLETED" and not rec["missing"]),
            "incomplete",
        )
        np.testing.assert_allclose(grant["cap_cny"], hours * 2.4)
        np.testing.assert_allclose(rec["estimated_cny"], rec["seconds"] * 2.4 / 3600)
        records.append(
            dict(
                job=job,
                revision=rev,
                state=rec["state"],
                seconds=rec["seconds"],
                stages=seconds,
                price=2.4,
                estimate=rec["estimated_cny"],
                limit=grant["cap_cny"],
            )
        )
    elapsed = sum(t["seconds"] for t in records)
    return dict(
        allocations=records,
        gpu_hours=elapsed / 3600,
        cpu_hours=4 * elapsed / 3600,
        estimate=elapsed * 2.4 / 3600,
        cap_cny=12.0,
        invoice=None,
        remaining_submissions=0,
    )


def signed_validation(path, old):
    def frame(where, name, pin=False):
        file = where / (name + ".tsv")
        if pin:
            require(sha(file.read_bytes()) == PREVIOUS[name], name)
        return pd.read_csv(file, sep="\t", float_precision="round_trip")

    hist = frame(old, "overview", True).set_index("epoch")
    full = frame(path, "continuous")
    cover = frame(path, "coverage")
    days = frame(path, "daily")
    by = frame(path, "dynamics")
    gaps = []
    result = []
    require(set(full.epoch) == {6, 8, 11} and len(full) == 24 and len(cover) == 402, "unreported checkpoint")
    for e in (6, 8, 11):
        sub = cover[cover.epoch == e]
        for arm in "AB":
            cat = sub[sub.arm == arm]
            require(len(cat.site.unique()) == len(cat) == 67 and (cat.windows == 10).all(), "missing stations")
            if arm == "A":
                require(cat.strict.sum() == hist.loc[e, "strict"], "strict check")
            result.append(
                dict(
                    epoch=e,
                    arm=arm,
                    sites=len(cat),
                    windows=int(cat.windows.sum()),
                    strict=int(cat.strict.sum()),
                    negative_days=int(cat.negative_days.sum()),
                    max_closure=cat.max_closure.max(),
                    r15_alignment=cat.max_alignment.max() if arm == "A" else None,
                )
            )
    for _, r in full.iterrows():
        ref = hist.loc[r.epoch]
        mae, bias = {
            "annual": ("mae", "bias"),
            "2010": ("end_abs", "end_bias"),
            "rolling5": ("net5_mae", "net5_bias"),
            "late15": ("late_net_abs", "late_net_bias"),
        }[r.period]
        gaps.extend(abs(r[k] - ref[v + "_" + r.part]) for k, v in [("mae", mae), ("bias", bias)])
        if r.period in ("2010", "late15"):
            key = "end_" if r.period == "2010" else "late_net_"
            gaps.append(abs(r.R2 - ref[key + r.part + "_r2"]))
    require(max(gaps) < 1e-8, "archived metrics drift")
    jointly = days[days.period == "1961-2010"].merge(by, on=["epoch", "arm", "variable"], validate="one_to_one")
    require(len(jointly) == len(by), "missing process")
    np.testing.assert_allclose(jointly.R2, jointly.pooled_R2, atol=1e-10, rtol=0)
    np.testing.assert_allclose(jointly.rmse**2 * jointly.N, jointly.total_sse, atol=1e-8, rtol=1e-10)
    times = frame(old, "training", True)
    # A paired checkpoint comparison avoids conflating improvement on a teacher
    # start with improvement when the model must reach that start by itself.
    changes = []
    for name, prefix, count in (("annual", "", 50), ("windows", "net_", 10)):
        tab = frame(path, name)
        for pool in ("AGB", "BGB"):
            measures = abs(tab["model_" + prefix + pool] - tab["teacher_" + prefix + pool])
            group = measures.groupby([tab.epoch, tab.arm, tab.site])
            require((group.size() == count).all(), "time coverage")
            paired = group.mean().unstack("epoch")
            require(paired.shape == (134, 3) and not paired.isna().any().any(), "site pairs")
            for arm in "AB":
                a = paired.loc[arm]
                for e in (8, 11):
                    diff = a[e] - a[6]
                    loo = (diff.sum() - diff) / 66
                    changes.append(
                        dict(
                            epoch=e,
                            arm=arm,
                            metric=prefix + pool,
                            change=diff.mean(),
                            pct=100 * (a[e].mean() / a[6].mean() - 1),
                            mae_improved=int((diff < 0).sum()),
                            median_change=diff.median(),
                            loo_min=loo.min(),
                            loo_max=loo.max(),
                        )
                    )
    return dict(
        coverage=result,
        metric_max_gap=max(gaps),
        checked_scores=len(gaps),
        change_vs_epoch6=changes,
        old_epoch_6_to_11_median_seconds=times[times.epoch.between(6, 11)][["train_s", "evaluation_s"]]
        .median()
        .to_dict(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("tables", type=Path)
    p.add_argument("--previous", type=Path)
    a = p.parse_args()
    previous = a.previous or a.root.parent / "d17_20261231/fit-c-06-15/tables"
    r = dict(cost=cost(a.root), validation=signed_validation(a.tables, previous))
    with (a.tables / "receipt.json").open("x") as f:
        json.dump(r, f, sort_keys=True, indent=2, allow_nan=False)
    print(r["cost"]["estimate"], r["validation"]["metric_max_gap"])
