"""Reconcile D19 free preflight receipts and estimate, never submit, a separate GPU pilot.

Requires Python and NumPy, archived receipts plus D18 timing tables. No simulations.
"""

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import mean

import numpy as np

from ..d17 import c_config
from ..d17.split import require, sha
from . import audit, plan, spec

RELEASE = "c4dcd1dfbb73df0677a1c277587f48711e5f1a76"
TAG = "hybrid-d19-fit-01"


def write_once(path, raw):
    if path.exists():
        require(path.read_bytes() == raw, "non-reproducible file " + str(path))
    else:
        with path.open("xb") as fout:
            fout.write(raw)


def table(path, rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_once(path, f.getvalue().encode())


def receipts(root):
    releases = {}
    n = 0
    for group in ("controls", "update", "tail", "deployment"):
        loc = root / "receipts" / group
        for rec in (loc / "remote.sha256").read_text().splitlines():
            finger, name = rec.split("  ", 1)
            item = loc / name
            require(item.resolve().is_relative_to(loc) and sha(item.read_bytes()) == finger, "copied file " + name)
            n += 1
        for reg in (loc / "transfer" / TAG).glob("r*/registration.json"):
            v = json.loads(reg.read_bytes())["release"]
            wd = reg.parent
            require(
                v["rev"] == wd.name
                and v["checks"] == sha((wd / "checks.sha256").read_bytes())
                and v["source_sha256"] == sha((root / (wd.name + ".bundle")).read_bytes())
                and (wd / "commit.txt").read_text().strip() == v["commit"],
                "deployment receipt",
            )
            require(releases.setdefault(wd.name, v) == v, "deployment drift")
    release = releases["r01"]
    log = (root / "receipts/deployment/transfer" / TAG / "r01/check.log").read_text()
    require(
        release["commit"] == RELEASE
        and release["parent_sha"] == spec.BASE["architecture"]
        and "registered budget None" in log
        and "'mock_steps': 680" in log
        and "'interruption_after': 173" in log
        and "'real_updates': 0" in log
        and "ready " + spec.PIN in log,
        "launch checks",
    )
    require(release["loss_sha256"] == c_config.PIN, "C definition")
    return dict(checked_copies=n, release=release, revisions={k: v["commit"] for k, v in releases.items()})


def small(root):
    def trial(group, rev, kind):
        loc = root / "receipts" / group / "outputs/research" / TAG / (rev + "-" + kind)
        env = json.loads((loc / "runtime.json").read_bytes())
        require(env["device"] == "cpu" and not env["job"], "paid or unexpected device")
        rec = audit.read(loc / (kind + ".json"))
        require(rec["design"] == spec.PIN, "changed candidate")
        return rec

    parity = trial("controls", "r82", "parity")
    physics = trial("controls", "r82", "physics")
    smoke = trial("update", "r83", "smoke")
    tail = trial("tail", "r84", "verify")
    require(
        physics["days"] == 7300
        and tail["tail"] == list(map(list, plan.order(1)[-10]))
        and tail["mask"] == [True] * 23 + [False] * 9
        and tail["validation_reader_years"] == 10
        and tail["validation_forecasts"] == 0
        and tail["parity"] == parity["gaps"],
        "pilot or shape",
    )
    rows = smoke["rows"]
    checked = plan.verify_epoch(dict(smoke=list(spec.CASES)), 1, rows)
    require(
        checked["used"] == 4
        and checked["isolated"] == 0
        and rows[1]["enter"] == rows[0]["exit"]
        and smoke["optimizer_exact"]
        and smoke["column_exact"]
        and smoke["published"] == 0,
        "trial continuation",
    )
    for r, p in zip(rows, smoke["meta"], strict=True):
        require(p["optimizer"] == r["after"] and p["carry"] == r["exit"] and p["step"] == r["step"], "restart hash")
    require(
        rows[0]["grad_parts"][1] == 0 and min(rows[0]["grad_parts"][2:]) > 0 and min(rows[1]["grad_parts"]) > 0,
        "signal",
    )
    probe = json.loads(Path(__file__).with_name("probe.json").read_bytes())
    for key in ("attempted", "components", "events", "prediction", "loss", "gradient", "step_l2", "grad_parts"):
        require(rows[0][key] == probe[key], "CPU/GPU gate reference")
    raw = (root / "receipts/update/outputs/research" / TAG / "r83-smoke/smoke.json").read_bytes()
    require(
        sha(raw) == probe["source_sha256"] and json.loads(raw)["sha256"] == probe["source_seal"], "V100 guard origin"
    )
    trial = smoke["group_probe"]
    require(max(trial["adam_gap"]) < 1e-12, "independent Adam update")
    details = []
    for k, r in enumerate(trial["groups"]):
        np.testing.assert_allclose(r["loss"], np.mean(np.asarray(rows[0]["components"])[:, k]))
        details.append(
            dict(
                group=r["group"],
                coefficient=0.2,
                loss=r["loss"],
                share=0.2 * r["loss"] / rows[0]["loss"],
                **dict(zip(trial["parts"], r["norms"], strict=True)),
            )
        )
    table(root / "groups.tsv", details)
    table(
        root / "updates.tsv",
        [
            dict(
                step=r["step"],
                start=r["attempted"][0][1],
                count=r["effective"],
                loss=r["loss"],
                inherited_lr=r["lr"][0],
                new_lr=r["lr"][1],
                total_norm=r["gradient"],
                **dict(zip(trial["parts"], r["grad_parts"], strict=True)),
                max_balance=np.max(r["ledger"]),
                read=r["read_s"],
                compute=r["compute_s"],
                stack=r["stack_s"],
                transfer=r["transfer_s"],
                readback=r["readback_s"],
                wall=r["wall_s"],
            )
            for r in rows
        ],
    )
    peak = max(max(np.max(r["ledger"]) for r in rows), max(x["peak"] for x in physics["blocks"]))
    require(peak < 1e-8, "closure")
    return dict(
        used=checked["used"],
        isolated=checked["isolated"],
        optimizer_check=trial["adam_gap"],
        physical_max=float(peak),
        effective_tail=sum(tail["mask"]),
        receipts=tail["validation_receipts"],
        warm_update_cpu=mean(x["compute_s"] for x in rows),
        smoke_build=smoke["build"],
        fd=max(r["direction"]["max_abs"] for r in physics["blocks"] if "direction" in r),
        nominal_updates=0,
        promotable=False,
    )


def timing(root, pair):
    data = list(audit.table(root.parent / "d18_fit_01/tables/training.tsv"))

    def elapsed(k):
        return [float(r[k]) for r in data]

    t = elapsed("train_s")
    v = elapsed("validation_s")
    require(elapsed("steps") == [170] * 3 and elapsed("used") == [5350] * 3, "historical budget geometry")
    train4 = t[0] + 3 * mean(t[1:])
    base = train4 + v[0] + 3 * mean(v[1:])
    observed = [
        r
        for r in audit.table(root.parent / "d18_eval_01/tables/batches.tsv")
        if r["group"] == "validation" and r["epoch"] == "2"
    ]
    require(len(observed) == 5 and sum(int(r["stations"]) for r in observed) == 67, "process check")
    validation = sum(float(r["seconds"]) for r in observed)
    step = mean(elapsed("compute_s")) / 170
    multiplier = mean(pair["new"]["seconds"]) / mean(pair["old"]["seconds"])
    # Time allowances, NOT a prediction of convergence or a GPU speed measurement.
    # Compilation counted in train4. E0 + four detailed evaluations are counted separately.
    scenarios = []
    for extra in (1.0, multiplier, 1.25, 1.50):
        h = ((train4 + 5 * validation + 3 * step) * extra + 600.0) / 3600
        scenarios.append(dict(factor=extra, hours=h, card=2.2 * h, cpu=0.2 * h, estimated_cny=h * 2.4))
    table(root / "cost.tsv", scenarios)
    return dict(
        D18_full_s=base,
        D18_training_s=train4,
        D18_compute_s_per_step=step,
        D18_detailed_evaluation_s=validation,
        CPU_ratio=multiplier,
        extra_setup_io_s=600,
        candidate=scenarios,
        cap_hours=9,
        cap_cny=21.60,
        paid_now=0.0,
        gpu_measured=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign", type=Path)
    root = p.parse_args().campaign.resolve()
    prior = json.loads((root / "audit.json").read_bytes())
    require(prior["design_lf"] == spec.PIN and prior["lai"]["n"] == 26750, "host audit")
    result = dict(receipts=receipts(root), trial=small(root), cost=timing(root, prior["sample"]["parity"]))
    write_once(root / "summary.json", (json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n").encode())
    print("verified", result["receipts"]["checked_copies"], "files", result["trial"], result["cost"])


if __name__ == "__main__":
    main()
