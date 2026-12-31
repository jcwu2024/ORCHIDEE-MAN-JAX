"""Independent, NumPy-only pilot readback. No trajectory, device, ZIP teacher or test access."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import plan, route, split
from .split import require, sha

INPUTS = "676d170942361af30357dd9dd89edf2eb32e816d1c3412a01f210dff03f3adb1"
RELEASE = "abd2339250fd1ef453068bcb79ca12c931528999a78b60e811e7377dfa480d79"
CPU = "ccb540cf9be20cc45c4a0bd8aae559c525725b66d61d795881608a1dde1d59e1"
FORWARD = "18dd0adec947e7cf749605bb688773b2eb060e75d3b652c2cee594dc288aea18"


SHAPE = "e0bbe62a502d84ca675c6e8cefee2f6e8beace721a69af1c0548d4ffd6e3a199"


def fingerprint(values):
    h = hashlib.sha256()
    for name, x in sorted(values.items()):
        require(x.dtype.kind in "biuf" and np.isfinite(x).all(), "numeric fields")
        h.update(json.dumps([name, x.shape, x.dtype.str], separators=(",", ":")).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def signed(directory, key, pin):
    home = directory / "review" / key
    raw = (home / "small.json").read_bytes()
    require(sha(raw) == pin and (home / (key + ".status")).read_text().strip() == "0", "outcome " + key)
    require("sealed " + pin in (home / (key + ".log")).read_text(), "log or receipt")
    r = json.loads(raw)
    require(r["passed"] == r["count"] > 0 and r["pilot"] and r["release"] == RELEASE, "pilot")
    return r


def read_checkpoint(path, pin, expected, binding):
    require(sha(path.read_bytes()) == pin, "parameter file")
    with np.load(path, allow_pickle=False) as z:
        keys = ("weights", "first", "second", "step")
        require(sorted(z.files) == sorted((*keys, "record")), "payload")
        record = json.loads(z["record"].tobytes())
        fields = {k: z[k] for k in keys}
    require(record["binding"] == binding and record["rows"] == expected, "protocol or rows")
    schedule = record["schedule"]
    batches = plan.order(binding["keys"], binding["batch"], schedule["epoch"])
    progress = plan.progress(schedule, batches, expected)
    require(int(fields["step"]) == schedule["accepted"] + progress["actual_updates"], "Adam counter")
    require(
        all(
            v.shape == (357857,) and v.dtype == np.float64 and np.isfinite(v).all()
            for v in (fields[k] for k in keys[:-1])
        ),
        "state shape or type",
    )
    require((fields["second"] >= 0.0).all() and np.any(fields["first"] != 0.0), "moments")
    return fields


def audit(directory):
    directory = Path(directory)
    require(sha((directory / "split/groups.tsv").read_bytes()) == split.PIN, "membership")
    allowed = route.read(directory / "routes", "train", RELEASE)
    valid = route.read(directory / "routes", "validation", RELEASE)
    inputs = signed(directory, "inputs-01", INPUTS)
    cpu = signed(directory, "cpu-01", CPU)
    f = signed(directory, "forward-01", FORWARD)
    trace = signed(directory, "shape-01", SHAPE)
    require(
        trace["jax"] == "0.4.38"
        and trace["components"] == [16, 5]
        and trace["annual"] == [16, 5, 2]
        and trace["completed_updates"] == 0
        and not trace["device_executed"],
        "trace only",
    )
    for i, record in enumerate([None, inputs, cpu, f, trace], 1):
        bundle = directory / "deploy" / f"r{i:02d}"
        reg = json.loads((bundle / "registration.json").read_bytes())["release"]
        require(
            reg["split"] == split.PIN and reg["overlay"] == (bundle / "identity.txt").read_text().split()[0],
            "registry revision",
        )
        require(
            sha((bundle / "source.bundle").read_bytes()) == reg["bundle_sha256"]
            and sha((bundle / "checks.sha256").read_bytes()) == reg["checks"],
            "source evidence",
        )
        if record is not None:
            require(record["code"] == reg["overlay"], "wrong test revision")
    require(set(allowed).isdisjoint(valid), "groups")
    home = directory / "review/cpu-01"
    b = cpu["binding"]
    require(sha((home / "normalization.json").read_bytes()) == b["stats"] and b["kind"] == "non-promotable", "scales")
    require(
        set(map(tuple, json.loads((home / "normalization.json").read_bytes())["keys"])) == set(map(tuple, b["keys"])),
        "calibration support",
    )
    for item in inputs["cases"]:
        require(
            allowed[item["site"]]["row"]["windows"][(item["first"] - 1961) // 5]["receipt"] == item["receipt"],
            "window source",
        )
    first = cpu["epochs"][0]["rows"][0]
    control = read_checkpoint(home / "slot-0.npz", cpu["segments"][0]["saved"][0]["sha"], [first], b)
    g = control["first"] / 0.1
    np.testing.assert_allclose(control["second"], 0.001 * g * g, rtol=1e-12, atol=1e-20)
    np.testing.assert_allclose(np.linalg.norm(g), min(first["gradient"], 1.0), rtol=1e-12)
    states = []
    train_s = []
    ledgers = []
    for i, e in enumerate(cpu["epochs"]):
        rec = json.loads((home / f"epoch-{i + 1:02}.json").read_bytes())
        raw = read_checkpoint(home / rec["file"], rec["sha256"], e["rows"], b)
        require(fingerprint(raw) == rec["state"] and rec["epoch"] == i and rec["final"], "state chain")
        states.append(rec["state"])
        for item in e["rows"]:
            require(item["accepted"] and all(item["member_ok"]) and not any(item["errors"]), "batch failed")
            np.testing.assert_allclose(np.mean(item["components"]), item["loss"], atol=1e-14, rtol=0.0)
            train_s.append(item["compute_s"])
            ledgers.append(np.max(item["ledger"]))
    require(
        len(set(states)) == 2 and rec == f["endpoint"] == json.loads((home / "head.json").read_bytes()),
        "frozen forecast",
    )
    forecast = f["forecast"]
    require(forecast["training_probe"] and set(forecast["rows"]) < set(allowed), "probe access")
    case = next(iter(forecast["rows"].values()))
    pred, ref = np.asarray(case["predicted"]), np.asarray(case["reference"])
    require(case["complete_years"] == 50 and pred.shape == ref.shape == (50, 2) and case["peak"] < 1e-8, "forecast")
    require([r["first"] for r in forecast["times"][0]["blocks"]] == list(route.YEARS), "all ten windows")
    err = np.vstack((np.zeros((1, 2)), pred - ref))
    for k, v in dict(
        mae=np.abs(err[1:]).mean(0),
        end_bias=err[-1],
        net5_mae=np.abs(err[5:] - err[:-5]).mean(0),
        late_net_bias=err[-1] - err[35],
    ).items():
        np.testing.assert_allclose(
            v, [case["metrics"][k + "_" + label] for label in ("AGB", "BGB")], atol=1e-12, rtol=0
        )
    parts = [cpu["first_groups"][k] for k in b["names"]]
    np.testing.assert_allclose([v["loss"] for v in parts], cpu["first_mean"], atol=1e-12)
    require(
        all(t["accepted"] and 0 < t["gradient"] < np.inf for t in parts) and max(ledgers) < 1e-8, "gradients or closure"
    )
    return dict(
        release=RELEASE,
        train=len(allowed),
        validation=len(valid),
        test_access=False,
        updated_keys=b["keys"],
        updates=int(raw["step"]),
        checkpoints=states,
        water_heat_loss_share=sum(cpu["first_mean"][:2]) / sum(cpu["first_mean"]),
        train_peak=float(max(ledgers)),
        compute_s=train_s,
        seconds_per_full_batch=float(np.mean(train_s[::2])),
        forecast_compute_s=sum(r["compute_s"] for r in forecast["times"][0]["blocks"]),
        forecast_ledger=case["peak"],
        late_bias=(err[-1] - err[35]).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    print(json.dumps(audit(p.parse_args().directory), sort_keys=True, indent=2))
