"""Independent evidence checks. No imports from simulation or optimization modules."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..d17 import c_config, split
from ..d17.split import require, sha
from . import metrics as M
from .summarize import OLD, OVERLAY

SLOT = "ddf7c6a8635842a1379a9348592baef9b73576769c782a41f8abadddb6a4c81a"
E6 = "e561611f240a1a3fe9f344071b0ca53ae95c7d2b8413eac14e55d891317e27ec"
ATTEMPT = "blocked-12-0074-1798797463374924741.json"
BLOCKED_SHA = "fb7c2a3ca0d61626cfda98a6369fcf9365d67e8afcc7e5c2e3762b36e2fd7b5c"


def read(p, pin=None):
    a = p.read_bytes()
    if pin:
        require(sha(a) == pin, p.name)
    return json.loads(a)


def deploy(root):
    names = ["r01", "r02", "r03", "r04", "r05", "r90", "r91"]
    commits = {}
    for name in names:
        p = root / "deploy" / name
        x = read(p / "registration.json")["release"]
        require(
            x["rev"] == name
            and x["parent_sha"] == OLD
            and x["commit"] == (p / "commit.txt").read_text().strip()
            and x["checks"] == sha((p / "checks.sha256").read_bytes())
            and x["source_sha256"] == sha((p / "source.bundle").read_bytes()),
            "lineage",
        )
        commits[name] = x["commit"]
    require(commits["r91"] == OVERLAY and commits["r05"] == commits["r90"], "unexpected revision")
    return commits


def treatment(directory):
    data = {}
    pair = {}
    for key in ("unchanged", "truncated"):
        record = read(directory / (key + ".json"))
        require(
            not any(record["errors"])
            and record["report"]["member_ok"] == [True, True]
            and record["keys"] == [["295.0-087.0", 2006], ["239.0-113.0", 2006]]
            and record["cut"] == (key == "truncated"),
            "two pilot lanes",
        )
        pair[key] = record["report"]
        path = directory / record["trace"]["path"]
        require(sha(path.read_bytes()) == record["trace"]["sha256"], "state gradient trace")
        with np.load(path, allow_pickle=False) as z:
            require(all(z[k].shape == (2, 1825) and np.isfinite(z[k]).all() for k in z.files), "daily sensitivities")
            fields = ("water.mc", "water.store", "plant.carbon", "plant.lai", "water.qsurf")
            info = {name: np.max(z[name][1].reshape(5, 365), axis=1).tolist() for name in fields}
            control = {name: np.max(z[name][0].reshape(5, 365), axis=1).tolist() for name in fields}
            days = {name: int(np.argmax(z[name][1])) + 1 for name in fields}
        data[key] = dict(
            l2=record["g"]["norm"],
            max_abs=record["g"]["largest_finite"],
            daily_peak=info,
            peak_day=days,
            control_295=control,
            valid=record["candidate_valid"],
        )
    tests = read(directory / "repair.json")
    for field in ("clock", "member_ok", "components", "events", "prediction", "ledger", "reference", "loss"):
        np.testing.assert_array_equal(pair["unchanged"][field], pair["truncated"][field])
    require(
        all(tests[k + "_gap"] == 0.0 for k in ("clock", "components", "events", "prediction", "ledger", "reference")),
        "forward modified",
    )
    return data


def pilot(directory, width):
    p = read(directory / "pilot.json")
    require(
        p["start"] == E6 and p["teacher_resets"] == p["published_weights"] == 0 and p["adam"] == "fresh",
        "contaminated pilot",
    )
    require(
        len(set(p["stations"])) == len(p["stations"]) == width and set(p["stations"]) <= set(split.groups()["train"]),
        "wrong pilot group",
    )
    prev = None
    rows = []
    receipts = set()
    for i, b in enumerate(p["blocks"]):
        year = 1961 + 5 * i
        r = read(directory / f"{year}.json")
        m = r["report"]
        require(
            b["year"] == year
            and r["keys"] == [[k, year] for k in p["stations"]]
            and r["candidate_valid"]
            and not any(r["errors"])
            and m["step"] == i + 1
            and r["cut"]
            and len(set(r["receipts"])) == width
            and receipts.isdisjoint(r["receipts"])
            and m["optimizer"]["raw_finite"]
            and m["optimizer"]["stable"]["finite"]
            and all(m["member_ok"])
            and r["g"]["n"] == r["g"]["finite"] == 357857
            and 0 < r["g"]["norm"] == b["norm"]
            and b["before"] != b["after"]
            and r["lr"] == b["lr"] == 2e-5,
            "invalid isolated update",
        )
        receipts.update(r["receipts"])
        np.testing.assert_allclose([r["g"]["norm"], m["optimizer"]["scaled"]], m["optimizer"]["native"], rtol=1e-11)
        np.testing.assert_allclose(r["clip"]["norm"], min(1, r["g"]["norm"]), rtol=1e-11)
        np.testing.assert_array_equal(m["clock"], 87600 * (i + 1))
        require(np.max(m["ledger"]) < 1e-8, "conservation")
        if prev:
            require(b["before"] == p["blocks"][i - 1]["after"], "Adam discontinuity")
            for head, key in [("model_start", "prediction"), ("teacher_start", "reference")]:
                np.testing.assert_allclose(r[head], np.asarray(prev[key])[:, -1], atol=1e-10, rtol=1e-12)
        else:
            np.testing.assert_array_equal(r["model_start"], 0.0)
            np.testing.assert_array_equal(r["teacher_start"], 0.0)
        # Independent, two-baseline replay of the stock and growth terms from the reported endpoints.
        scale = c_config.SCALE
        e = np.array(m["prediction"]) - m["reference"]
        start = np.array(r["model_start"]) - r["teacher_start"]
        d = np.diff(np.concatenate((start[:, None, :], e), axis=1), axis=1)
        for j, values, prefix in [(3, e, ""), (4, d, "d")]:
            a = values / [scale[prefix + k] for k in M.STOCK]
            ph = np.mean(a**2 / (1 + np.sqrt(1 + a**2)), axis=(1, 2))
            np.testing.assert_allclose(ph, np.array(m["components"])[:, j], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(np.mean(m["components"]), m["loss"], rtol=1e-12, atol=1e-12)
        rows.append(
            dict(
                year=year,
                mae=np.abs(e).mean((0, 1)).tolist(),
                change_mae=np.abs(d).mean((0, 1)).tolist(),
                start_gap=np.abs(start).max(),
                closure=np.max(m["ledger"]),
                gradient=r["g"]["norm"],
                loss=m["loss"],
                terms=np.mean(m["components"], axis=0).tolist(),
                events=np.sum(m["events"], axis=0).tolist(),
                update_size=m["optimizer"]["stable"]["step_l2"],
                seconds=r["seconds"],
                read_s=r["read_s"],
            )
        )
        prev = m
    require(len(rows) == p["trial_updates"] == (2 if width == 2 else 10), "pilot length")
    return dict(
        sites=p["stations"],
        trial_updates=len(rows),
        records=rows,
        elapsed=p["total_s"],
        build=p["build"],
        valid_windows=len(rows) * len(p["stations"]),
        published_weights=0,
    )


def batch(prefix, old):
    raw = read(prefix / "raw.json")
    pivot = read(prefix / "peak.json")
    others = read(prefix / "complement.json")
    bad = read(old / "evidence" / ATTEMPT, BLOCKED_SHA)
    attempt = bad["attempt"]["rejected"]
    attr = read(prefix / "attribution.json")
    repair = prefix.parent / (prefix.name.removesuffix("replay") + "repair")
    trial = read(repair / "truncated.json")
    require(
        read(repair / "repair.json")["epochs_committed"] == 0
        and raw["keys"] == trial["keys"] == bad["keys"]
        and set(k[0] for k in raw["keys"]) <= set(split.groups()["train"])
        and raw["size"] == 32
        and raw["source"] == SLOT
        and raw["step"] == bad["previous_step"] == 1922
        and trial["receipts"] == [item["receipt"] for item in bad["attempt"]["teacher"]]
        and trial["lr"] == attempt["lr"] == 0.00015
        and trial["cut"]
        and not any(trial["errors"]),
        "failure-batch alignment",
    )
    require(
        raw["objective_members"] == list(range(32))
        and attr["pivot"] == raw["keys"][attr["lane"]]
        and attr["lane"] == int(np.argmax([x["largest_finite"] for x in raw["d0"]]))
        and pivot["objective_members"] == [attr["lane"]]
        and sorted(pivot["objective_members"] + others["objective_members"]) == list(range(32)),
        "gradient additivity membership",
    )
    for item in (raw, pivot, others):
        require(
            item["updates"] == 0 and item["source"] == SLOT and not any(item["errors"]) and item["keys"] == raw["keys"],
            "unmatched replay",
        )
    x = raw["results"]
    y = trial["report"]
    for k in ("reference", "clock", "events", "member_ok"):
        np.testing.assert_array_equal(x[k], attempt[k])
        np.testing.assert_array_equal(y[k], x[k])
    for k in ("prediction", "components", "loss", "ledger"):
        np.testing.assert_allclose(x[k], attempt[k], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(y[k], x[k])
    for rec in (raw, trial):
        require(len(rec["d0"]) == 32 and all(g["finite"] == g["n"] == 11 for g in rec["d0"]), "nonfinite member")
        require(rec["g"]["n"] == rec["g"]["finite"] == 357857, "nonfinite weight gradient")
    np.testing.assert_allclose(x["optimizer"]["old"]["step_l2"], attempt["step_l2"], rtol=1e-8, atol=1e-12)
    require(trial["candidate_valid"] and x["optimizer"]["raw_finite"] and all(y["member_ok"]), "repair not accepted")
    require(
        x["optimizer"]["native"] is None
        and x["optimizer"]["old"]["clip"] == 0.0
        and attr["full_vs_reconstructed"]["relative_l2"] < 1e-10
        and max(np.ravel(y["ledger"])) < 1e-8
        and not attempt["accepted"],
        "replay/repair evidence mismatch",
    )
    np.testing.assert_allclose(x["optimizer"]["scaled"], raw["g"]["norm"], rtol=1e-11)
    np.testing.assert_allclose(y["optimizer"]["native"], trial["g"]["norm"], rtol=1e-11)
    np.testing.assert_allclose(trial["clip"]["norm"], min(1, trial["g"]["norm"]), rtol=1e-11)
    return dict(
        full=raw["g"],
        all_352_d0_finite=True,
        pivot=attr["pivot"],
        pivot_gradient=pivot["g"],
        other_gradient=others["g"],
        linearity=attr["full_vs_reconstructed"],
        direction=attr["full_vs_one"],
        max_mc_norm=max(q["norm"] for q in raw["d0"]),
        pivot_events=x["events"][attr["lane"]],
        median_events=np.median(x["events"], axis=0).tolist(),
        pivot_components=x["components"][attr["lane"]],
        max_events=np.max(x["events"], axis=0).tolist(),
        uncut=x["optimizer"],
        cut=y["optimizer"],
        new=trial["g"],
        replay_vs_historical=raw["archive"],
        new_max_mc_norm=max(q["norm"] for q in trial["d0"]),
        repair_read_s=trial["read_s"],
        repair_build=read(repair / "repair.json")["build"],
        max_prediction_gap=np.abs(np.asarray(x["prediction"]) - y["prediction"]).max(),
        max_loss_gap=np.abs(np.asarray(x["components"]) - y["components"]).max(),
        loss=x["loss"],
        updates=0,
        build=raw["build"],
        raw_seconds=raw["seconds"],
        repair_seconds=trial["seconds"],
    )


def verify(root, dst, job, previous, cpu_only=False):
    v = root / "evidence"
    audit = dict(
        deploy=deploy(root),
        five_day_cpu=treatment(v / "cut-04"),
        daily_cpu=treatment(v / "cut-05"),
        ten_year_cpu=pilot(v / "rolling-05", 2),
    )
    if not cpu_only:

        def stage(k):
            p = v / f"r91-{job}-{k}"
            meta = read(p / "runtime.json")
            require(
                meta["mode"] == k
                and meta["job"] == job
                and meta["overlay"] == OVERLAY
                and meta["base"] == OLD
                and "V100" in meta["device"],
                "wrong stage",
            )
            return p

        for item in ("best", "later", "repair"):
            stage(item)
        audit.update(
            daily_v100=treatment(stage("trace")),
            fifty_year_v100=pilot(stage("pilot"), 8),
            replay=batch(stage("replay"), previous),
        )
    if dst:
        with dst.open("x") as f:
            json.dump(audit, f, sort_keys=True, indent=2, allow_nan=False)
    return audit


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--job", default="17875173")
    cli.add_argument("--cpu-only", action="store_true")
    a = cli.parse_args()
    print(
        verify(
            a.root, a.destination, a.job, a.previous or a.root.parent / "d17_20261231/fit-c-06-15", a.cpu_only
        ).keys()
    )
