"""Offline D17 transaction, restart, deployment and device evidence. No JAX or physical run."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from . import audit, isolation, plan, route, speed, split
from .split import require, sha

REFS = {
    "r10": "1171b06443655333e09ddc20fbf5a6452ffaae5f",
    "r11": "f8b9518d5b2ddd5f5335ca46881aa826af97266b",
    "r12": "625a59a3590ccd4d56006c2176b285d164605fd6",
}
PINS = {
    "isolate-01": "8cf7e0757f33e48969ab756db4c1bdaf2599882478690738b4fe5a7e34ac1b20",
    "segment-01": "c02151689817e28d49ca165f68e84f381ae8b9e3ea9296f99944c77e70e796d8",
    "transfer-01": "46e70c4daf78b93d2d623604860fc95c4d2c64cca4b08345a8d0e866d6138ab1",
}
JOB = "17842227"


def read(path):
    return json.loads(path.read_bytes())


def completed(ev, name):
    require((ev / (name + ".status")).read_text().strip() == "0", "status " + name)
    return (ev / (name + ".log")).read_text(encoding="utf8")


def verify_runtime(home):
    folder = home / "optimize-01"
    ev = folder / "evidence"
    rebuilt = read(folder / "runtime/rebuild.json")
    support = folder / "runtime/support-v1.zip"
    require(sha(support.read_bytes()) == rebuilt["support_sha256"], "compat")
    releases = {}
    for key, commit in REFS.items():
        root = home / "deploy" / key
        rel = read(root / "registration.json")["release"]
        require(rel["overlay"] == commit and rel["split"] == split.PIN, "ref")
        require(
            rel["bundle_sha256"] == sha((root / "source.bundle").read_bytes())
            and rel["checks"] == sha((root / "checks.sha256").read_bytes()),
            "code evidence",
        )
        releases[key] = rel
        if key == "r10":
            continue
        require(
            rel["support_sha256"] == rebuilt["support_sha256"]
            and rel["archive_sha256"] == rebuilt["source_sha256"]
            and rel["data_sha256"] == audit.RELEASE
            and rel["physics"] == route.BIND["jax_tree"],
            "source or physics",
        )
        pins = {s[66:]: s[:64] for s in (root / "checks.sha256").read_text().splitlines()}
        with zipfile.ZipFile(support) as z:
            require(len(z.namelist()) == rebuilt["support_files"] == 149, "support members")
            for k in z.namelist():
                require(sha(z.read(k)) == pins[rel["runtime"] + "/" + k], k)
        public = read(folder / "runtime/public.json")
        for k, v in public.items():
            base = str(route.RT.as_posix()) if k.startswith("toolchains/") else rel["environment"]
            require(pins[base + "/" + k] == v, k)
    for name, key in (
        ("check-fit-04", "r11"),
        ("transfer-01", "r11"),
        ("check-fit-05", "r12"),
        ("speed-r12-check-verified", "r12"),
        ("speed-r12-cpu", "r12"),
    ):
        lines = completed(ev, name).splitlines()
        (w,) = (json.loads(line.removeprefix("D17_RUNTIME ")) for line in lines if line.startswith("D17_RUNTIME "))
        rel = releases[key]
        require(
            w["commit"] == rel["overlay"]
            and w["source_sha256"] == rel["archive_sha256"]
            and w["support_sha256"] == rel["support_sha256"]
            and w["versions"]["jax"] == w["versions"]["jaxlib"] == "0.4.38",
            "runtime",
        )
        require(
            w["sys_path"][:3] == [rel["path"], rel["sources"], rel["runtime"] + "/python"]
            and all(s.startswith(rel["runtime"] + "/") for s in w["project_maps"])
            and set(w["origins"]) == {"support", "release"},
            "project imports",
        )
        require(
            not any(p in str(w) for p in ("hybrid-d15", "hybrid-batch", "c108-359", "/reference/")), "old dependency"
        )
    require("status 0" in (ev / "loader-r12.log").read_text(), "CUDA plugin link test")
    return rebuilt


def recovery(ev, name, values):
    d = ev / name
    final = read(d / "head.json")
    require(
        final == values["restored"] == read(d / "epoch-01.json") and final["cursor"] == 2 and final["final"], "endpoint"
    )
    with np.load(d / final["file"], allow_pickle=False) as z:
        data = json.loads(z["record"].tobytes())
    binding, rows = data["binding"], data["rows"]
    require(
        binding["code"] == values["code"]
        and binding["policy"] == isolation.POLICY
        and binding["kind"] == "non-promotable"
        and binding["source"] == audit.RELEASE
        and binding["split"] == split.PIN,
        "identity",
    )
    state = audit.read_checkpoint(d / final["file"], final["sha256"], rows, binding)
    require(audit.fingerprint(state) == final["state"] and int(state["step"]) == 2, "state fingerprint")
    first = d / "slot-0.npz"
    ref = values.get("prefix", {})
    raw = audit.read_checkpoint(first, ref.get("sha256", sha(first.read_bytes())), rows[:1], binding)
    require(int(raw["step"]) == 1 and int(state["step"]) == 2 and len(rows[1]["updated"]) == 1, "prefix and tail")
    schedule = data["schedule"]
    report = plan.progress(schedule, plan.order(binding["keys"], 2, 0), rows)
    require(report["counts"] == values.get("complete", values.get("after"))["counts"], "counts")
    return report, rows


def cpu(home):
    ev = home / "optimize-01/evidence"
    samples = {}
    for name, pin in PINS.items():
        x = read(ev / name / "small.json")
        require(sha((ev / name / "small.json").read_bytes()) == pin and "sealed " + pin in completed(ev, name), "seal")
        require(
            x["passed"] == x["count"]
            and x["control"] == audit.CPU
            and x["pilot"]
            and x["x64"]
            and x["code"] == REFS["r11" if name == "transfer-01" else "r10"],
            "wrong pilot",
        )
        samples[name] = x
    isolated, segment, migrated = (samples[k] for k in PINS)
    eq = isolated["agreement"]
    require(eq["matched"] and max(eq["max_abs"].values()) == 0 and segment["agreement"]["matched"], "control")
    coverage, rows = recovery(ev, "isolate-01", isolated)
    require(
        coverage["rescued_batches"] == coverage["isolated"] == 1
        and coverage["counts"]["updated"]["windows"] == 2
        and rows[0] == isolated["attempt"]
        and rows[0]["rejected"]["gradient"] is None
        and rows[0]["rejected"]["loss"] is None
        and max(isolated["continuous_tail"].values()) == max(isolated["first_replay"].values()) == 0,
        "rescue",
    )
    blocked = read(ev / "isolate-01" / "blocked" / isolated["block"])
    require(
        blocked["cursor"] == blocked["previous_step"] == 0
        and not blocked["attempt"]["updated"]
        and len(blocked["attempt"]["failed"]) == 2
        and blocked["error"] == isolated["block_reason"],
        "all failed",
    )
    transfer, _ = recovery(ev, "transfer-01", migrated)
    require(
        transfer["counts"]["updated"]["windows"] == 3
        and migrated["first"]["matched"]
        and max(migrated["second_max_abs"].values()) <= speed.TOL,
        "restart",
    )
    check = migrated["forecast"]
    require(
        check["training_probe"]
        and check["passed"] == check["count"] == 1
        and check["rows"]["311.0-121.0"]["complete_years"] == 50,
        "cold rollout",
    )
    control = speed.read_trial(ev / "speed-r12-cpu")
    require(
        sha((ev / "speed-r12-cpu/trial.json").read_bytes())
        == "2e8f8b940d5e34e79b67d2c5654b955625f374418bdebee52fddecd938069216"
        and control["code"] == REFS["r12"]
        and control["timing"]["accepted_edge"],
        "CPU reference",
    )
    prior = read(home / "v100-01/evidence/edge-01/small.json")["edge"]
    prior["updated"] = prior["supported"]
    delta = speed.rows_equal(control["rows"][0], prior)
    with np.load(ev / "speed-r12-cpu/proof.npz", allow_pickle=False) as z:
        require(
            np.array_equal(z["weighted_gradient"], speed.gradient(z["0_first"], control["rows"][0])), "full gradient"
        )
    return dict(
        control=eq["max_abs"],
        isolated=coverage,
        tail=isolated["continuous_tail"],
        blocked=isolated["block_reason"],
        compare_segment=segment["agreement"]["max_abs"],
        two_windows_compute_s=[r["control_row"]["compute_s"] for r in (isolated, segment)],
        migrated_first=migrated["first"]["max_abs"],
        migrated_second=migrated["second_max_abs"],
        migrated_50y=check["rows"]["311.0-121.0"]["peak"],
        edge_max_abs=delta,
        edge_compute_s=control["timing"]["compute_s"],
        edge_gradient=control["rows"][0]["gradient"],
    )


def panel(home):
    path = home / "optimize-01"
    log = (path / "evidence/stream-r12.log").read_text().splitlines()
    require(
        log[-1] == "status 0" and log[0] == "SHA256 " + sha((path / "runtime/stream-r12.py").read_bytes()), "input log"
    )
    (s,) = [json.loads(line[7:]) for line in log if line.startswith("STREAM ")]
    keys, _ = speed.cases(home / "v100-01/evidence/gpu-17837197-16")
    db = route.read(home / "routes", "train", audit.RELEASE)
    require(
        s["receipts"] == [db[key]["row"]["windows"][(year - 1961) // 5]["receipt"] for key, year in keys],
        "input receipt",
    )
    require(
        s["sha"] == REFS["r12"] and s["keys"] == list(map(list, keys)) and s["updates"] == 0 and s["readers"] == 2,
        "no training",
    )
    for c in speed.CONFIGS:
        n = int(c.split("-")[0])
        require(s["signatures"][c] == dict(prediction=[n, 5, 2], terms=[n, 5], weights=[357857]), c)
    return dict(
        windows=len(keys),
        stations=len({k[0] for k in keys}),
        read_s=s["elapsed_read_s"],
        windows_per_s=s["windows_per_s"],
        rss_kib=s["rss_kib"],
        ordered_seconds=[r["read_s"] for r in s["ordered"]],
    )


def check(home):
    folder = home / "optimize-01"
    grant = read(folder / "authorization.json")
    ledger = folder / "ledger"
    require(
        read(ledger / "paid-speed.json")["grant"] == grant
        and grant["sha"] == REFS["r12"]
        and grant["attempts"] == 1
        and grant["cost_cny_max"] == 1.8
        and grant["no_retry"]
        and not grant["formal_training"]
        and (ledger / "submitted-01").read_text().strip() == "Submitted batch job " + JOB
        and (ledger / "attempt-01").read_text().split()[-1] == REFS["r12"],
        "authorization",
    )
    return dict(deployment=verify_runtime(home), cpu=cpu(home), input=panel(home), job=JOB)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    print(json.dumps(check(p.parse_args().root), sort_keys=True, indent=2))
