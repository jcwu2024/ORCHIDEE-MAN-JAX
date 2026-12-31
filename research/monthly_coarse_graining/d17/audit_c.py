"""Read the archived r15 evidence without JAX. No simulation, device, raw teacher or held-out data."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..d16.restart import fingerprint
from . import c_config, loss_review, loss_stats, plan, route, verify_c
from .split import require, sha

REV = "1040c792eb8f851d305c8f95f0d8f77f087920c3"
PILOT = "probe-c-r15-cpu"
ROOT = "scale-c-01"


def unseal(path):
    record = json.loads(path.read_bytes())
    require(sha(route.encode(record["payload"])) == record["sha256"], "changed probe file")
    return record["payload"]


def check(home):
    folder = home / ROOT
    check = verify_c.audit(home)
    registered = home / "deploy/r15"
    reg = json.loads((registered / "registration.json").read_bytes())["release"]
    require(reg["overlay"] == REV and reg["loss_sha256"] == check["sha256"] == c_config.PIN, "release")
    for key, filename in (("checks", "checks.sha256"), ("bundle_sha256", "source.bundle")):
        require(loss_review.digest(registered / filename) == reg[key], "release file")
    for n in (1, 5):
        log = (folder / "logs" / f"check-c-r15-{n}.log").read_text(encoding="utf8")
        require(
            f"through_epoch={n}," in log
            and "check=True" in log
            and "batch=32, evaluation_batch=16" in log
            and c_config.PIN in log
            and plan.describe(plan.population(), 32, 0)["digest"] in log,
            "CLI",
        )
        runtime = json.loads(log.split("D17_RUNTIME ")[-1])
        require(
            runtime["commit"] == REV
            and runtime["entry"] == "train"
            and not any(k.startswith("teacher") for k in runtime["opened"]),
            "metadata probe",
        )
    trial = folder / PILOT
    require((folder / "logs" / (PILOT + ".status")).read_text().strip() == "0", "free test exit")
    binding = unseal(trial / "binding.json")
    gate = unseal(trial / "device-gate.json")
    probe = unseal(trial / "verified.json")
    require(
        binding["kind"] == "non-promotable"
        and binding["loss"] == c_config.binding()
        and binding["code"] == probe["code"] == REV
        and binding["replay"] == "nested"
        and binding["stats"] == loss_review.digest(trial / "normalization.json")
        and gate["run"] == sha(route.encode(binding))
        and gate["row"]["accepted"]
        and gate["applied_updates"] == 0
        and probe["rejected_incompatible"]
        and probe["formal_updates"] == 0
        and probe["parameters"] == 357857,
        "isolation",
    )
    ref = home / loss_review.BASE / "evidence" / ("loss-targets-" + loss_review.JOB)
    old = [loss_stats.read_result(ref, f"forward-{i}") for i in range(4)]
    require(
        all(x["initial"] == probe["initial"] and x["input_stats"] == binding["stats"] for x in old), "matched start"
    )
    panel = {tuple(r["key"]): r for x in old for r in x["rows"]}
    first = probe["steps"][0]["row"]
    deltas = []
    for i, k in enumerate(first["updated"]):
        record = panel[tuple(k)]
        np.testing.assert_array_equal(record["truth"], first["reference"][i])
        np.testing.assert_allclose(record["stock"], first["prediction"][i], rtol=0, atol=1e-9)
        groups = record["groups"][1].copy()
        z = (np.array(record["stock"]) - record["truth"]) / [c_config.SCALE["AGB"], c_config.SCALE["BGB"]]
        groups[3] = float(np.mean(np.hypot(1, z) - 1))
        deltas.append(np.max(np.abs(np.array(groups) - first["components"][i])))
    require(max(deltas) < 1e-10, "actual C vs reconstructed scores")
    require(
        probe["steps"][1]["head"]["final"] and probe["steps"][2]["head"]["file"] == "slot-0.npz",
        "second pilot epoch rotates the first temporary slot",
    )
    rows = []
    prior = None
    schedule = plan.start()
    for step, snap in enumerate(probe["steps"], start=1):
        meta = snap["head"]
        row = snap["row"]
        require(
            row["accepted"]
            and row["numerical"]
            and row["gradient"] > 0
            and row["step_l2"] > 0
            and row["step"] == step
            and not row["failed"]
            and max(map(max, row["ledger"])) < 1e-8,
            "real update",
        )
        rows.append(row)
        require(
            meta["binding"] == gate["run"] and meta["serial"] == step - 1 and meta["cursor"] == len(rows),
            "checkpoint cursor",
        )
        if step == 1:
            # The on-node restore proved byte identity before this slot rotated. The endpoint keeps the row.
            require(meta["file"] == "slot-0.npz" and not meta["final"], "first snapshot")
        else:
            expected = "epoch-01.npz" if step == 2 else "slot-0.npz"
            path = trial / expected
            require(meta["file"] == expected and meta["sha256"] == loss_review.digest(path), "snapshot")
            with np.load(path, allow_pickle=False) as f:
                record = json.loads(f["record"].tobytes())
                require(
                    record["binding"] == binding
                    and record["schedule"] == schedule
                    and record["rows"] == rows
                    and int(f["step"]) == step,
                    "checkpoint prefix",
                )
                values = {k: f[k] for k in ("weights", "first", "second", "step")}
            require(fingerprint(values) == meta["state"], "AdamW fingerprint")
            for k in ("weights", "first", "second"):
                require(values[k].size == 357857 and np.any(values[k]), "optimizer array")
            if prior is not None:
                np.testing.assert_allclose(
                    np.linalg.norm(values["weights"] - prior["weights"]), row["step_l2"], rtol=1e-11, atol=1e-14
                )
                clipped = (values["first"] - 0.9 * prior["first"]) / 0.1
                np.testing.assert_allclose(np.linalg.norm(clipped), min(1.0, row["gradient"]), rtol=1e-11)
                np.testing.assert_allclose(
                    values["second"], 0.999 * prior["second"] + 0.001 * clipped**2, atol=1e-17, rtol=1e-11
                )
            prior = values
        blocks = plan.order(binding["keys"], binding["batch"], schedule["epoch"])
        summary = plan.progress(schedule, blocks, rows)
        require(
            all(snap["audit"][k] == v for k, v in summary.items())
            and c_config.grouped(rows) == snap["audit"]["group_loss"],
            "effective coverage",
        )
        if meta["final"]:
            require(meta["epoch"] == 0 and summary["counts"]["updated"] == dict(stations=3, windows=3), "mini coverage")
            require(
                unseal(trial / "fit-01.json")["audit"]["group_loss"] == c_config.grouped(rows), "rebuilt end summary"
            )
            schedule = plan.pilot_next(schedule, len(rows))
            rows = []
    require(
        len(probe["steps"]) == 3
        and schedule["epoch"] == 1
        and len(rows) == 1
        and json.loads((trial / "head.json").read_bytes()) == meta,
        "continuation",
    )
    return dict(
        code=REV,
        scale=c_config.PIN,
        train_windows=5350,
        paired=check["panel"],
        actual_first_component_max=float(max(deltas)),
        gate=gate["keys"],
        device=probe["device"],
        max_balance=float(max(np.max(r["ledger"]) for r in [gate["row"], *(t["row"] for t in probe["steps"])])),
        elapsed_s=probe["seconds"],
        build=probe["build"],
        steps=[
            {
                k: t["row"][k]
                for k in ("step", "effective", "gradient", "initial_gradient", "step_l2", "compute_s", "loss")
            }
            for t in probe["steps"]
        ],
        formal_updates=0,
        formal_authorized=False,
        added_yuan=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    print(json.dumps(check(parser.parse_args().home), indent=2))
