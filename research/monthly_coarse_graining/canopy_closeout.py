"""Verify D11 transfer receipts, checkpoint provenance and existing score tables without model execution."""

import argparse
import json
import tarfile
from pathlib import Path

from . import canopy_archive as archive
from . import canopy_data as data
from . import canopy_inputs as inputs
from . import canopy_receive as rx
from . import canopy_run as launch
from . import canopy_train as train
from . import forge_checkpoint as ck
from . import forge_pool as pool
from .delivery_capture import sha, verify

TRANSPORT = "d5c432eda35fe84f25f1f3933d07f0a3006001ac40decba948e17a52e6100c41"
SELECTED = f"check-03 {rx.READY} {archive.REVISION}\n"


def shipping(home, nas, *, complete=False):
    """Compare actual remote readbacks to immutable NAS receipts, not to the SCP exit code."""
    index = inputs.catalogue(home / "transfer/data", launch.SHARDS)
    signed = nas / "transport/transport.json"
    files = json.loads(data.checked(signed, TRANSPORT).read_bytes())["files"]
    expected = {k[5:]: v for k, v in files.items() if k.startswith("data/")}
    for k, rec in index["shards"].items():
        verify(expected[k + ".zip"] == dict(sha256=rec["sha256"], bytes=rec["size"]), "archive mismatch")
    lines = (home / "logs/remote-data-01.log").read_text(encoding="utf-8-sig").splitlines()[:5]
    actual = {line.split()[1]: line.split()[0] for line in lines}
    verify(len(actual) == 5, "first transfer")
    times = []
    for line in (home / "receipts/delivered.jsonl").read_bytes().splitlines():
        batch = json.loads(line)
        verify(not actual.keys() & batch["pins"].keys(), "duplicate receipt")
        verify(batch["size"] == sum(expected[k]["bytes"] for k in batch["pins"]), "batch size")
        actual.update(batch["pins"])
        times.append(batch["elapsed"])
    verify(all(expected[k]["sha256"] == v for k, v in actual.items()), "readback mismatch")
    if complete:
        verify(set(actual) == set(expected), "missing data receipt")
    return dict(
        receipts=len(actual),
        required=len(expected),
        bytes=sum(expected[k]["bytes"] for k in actual),
        pending_bytes=sum(expected[k]["bytes"] for k in expected.keys() - actual.keys()),
        train=sum(
            len(v["sites"]) for k, v in index["shards"].items() if k.startswith("train-") and k + ".zip" in actual
        ),
        dev=sum(len(v["sites"]) for k, v in index["shards"].items() if k.startswith("dev-") and k + ".zip" in actual),
        verified_groups_after_first_s=round(sum(times), 2),
        manifest=launch.SHARDS,
        nas=TRANSPORT,
    )


def signed_report(read, name, expected=None):
    raw = read(name + "/run.json")
    pin = sha(raw)
    verify(json.loads(read(name + "/complete.json")) == {"report": pin}, "wrong marker " + name)
    verify(expected is None or expected == pin, "broken chain " + name)
    return json.loads(raw), pin


def check_fit(read, digests, arm, probe, index):
    base = arm + "/fit"
    report, pin = signed_report(read, base + ("/pause" if probe else ""))
    cfg = report["config"]
    count = 1 if probe else 91
    verify(
        cfg["arm"] == arm
        and cfg["parent"] == data.manifest()["fit"][arm + "-J"]
        and (cfg["seed"], cfg["order"]) == pool.groups("F")
        and cfg["stage"] == "F"
        and cfg["epoch"] == 0
        and cfg["schedule"] == list(pool.STAGES["F"])
        and cfg["x64"]
        and cfg["plan"] == train.PLAN
        and cfg["git"] == archive.REVISION
        and cfg["shards"] == launch.SHARDS
        and cfg["dataset"] == index["dataset"]
        and cfg["run"] == ("check-03" if probe else "epoch-01")
        and report["pilot"] == probe,
        "wrong F generation",
    )
    previous, steps, coverage = None, 0, {}
    for i, sites in enumerate(cfg["order"][:count], 1):
        path = f"{base}/batch-{i:03}"
        row, current = signed_report(read, path)
        verify(
            row["config"] == cfg
            and row["previous"] == previous
            and row["inputs"] == index["shards"][f"train-{i:03}"]["sha256"]
            and row["state"] == digests[path + "/state.npz"],
            "wrong checkpoint",
        )
        steps = ck.audit(row, sites, "F", i, steps)
        (event,) = row["records"]
        verify(event["attempted"] and (not row["updates"] or event["clock"] == 876000), "clock")
        for site in sites:
            verify(site not in coverage, "duplicate opportunity")
            coverage[site] = dict(batch=i, slots=1, tried=1, updated=row["updates"], days=18250 * row["updates"])
        previous = current
    summary = report["summary"]
    full = sum(v["updated"] for v in coverage.values())
    verify(
        summary["coverage"] == coverage
        and summary["step"] == steps
        and summary["full_update"] == full
        and summary["opportunities"] == summary["batches"] == count
        and summary["seen"] == len(coverage)
        and summary["station_days"] == 18250 * full
        and report["last"] == previous,
        "incomplete coverage",
    )
    return report, pin


def check_package(home, nas, group, job):
    """Inspect metadata and file digests only. Scores are produced on the compute node."""
    root = nas / group
    receipt = json.loads((root / (group + ".members.json")).read_bytes())
    payload = data.checked(root / (group + ".tar"), receipt["sha256"])
    verify(receipt["group"] == group and receipt["job"] == job, "wrong job")
    members = rx.verify_tar(payload, group, job)
    verify(receipt["members"] == members and receipt["entries"] == len(members), "member mismatch")
    probe = group == "preflight"
    prefix = f"outputs/research/{data.TAG}/" + ("check-03/" if probe else "epoch-01/")
    index = inputs.catalogue(home / "transfer/data", launch.SHARDS)
    digests = {k[len(prefix) :]: v["sha256"] for k, v in members.items() if k.startswith(prefix)}
    result = dict(archive=receipt["sha256"], entries=len(members), job=job, arms={})
    with tarfile.open(payload, "r:") as z:

        def read(path):
            return z.extractfile(prefix + path).read()

        outcomes = [k for k in digests if k.startswith("outcome-")]
        verify(len(outcomes) == 1, "expected one attempt")
        final = json.loads(read(outcomes[0]))
        verify(
            final["job"] == job
            and final["identity"]["commit"] == archive.REVISION
            and not any(final["status"].values()),
            "unsuccessful run",
        )
        if probe:
            ready = json.loads(read("ready.json"))["passed"]
        else:
            selected = f"transfer/{data.TAG}/selected.txt"
            verify(z.extractfile(selected).read().decode() == SELECTED, "unmatched rehearsal")
            box = "scores-" + "-".join(pool.ARMS)
            scores, result["scores"] = signed_report(read, box)
            verify(tuple(scores["arms"]) == tuple(pool.ARMS), "joint scores required")
            for name, digest in scores["tables"].items():
                verify(digests[box + "/" + name + ".tsv"] == digest, "wrong score table")
        for arm in pool.ARMS:
            fit, pin = check_fit(read, digests, arm, probe, index)
            ev, ev_pin = signed_report(read, arm + "/eval")
            if probe:
                tail, tail_pin = signed_report(read, arm + "/tail-only")
                verify(
                    ready[arm] == {"fit/pause": pin, "tail-only": tail_pin, "eval": ev_pin}
                    and tail["pause"] == pin
                    and fit["cursor"] == tail["cursor"]
                    and tail["tail_clock"] == 35040
                    and tail["cursor"]["next_batch"] == 2
                    and tail["cursor"]["next_sites"] == fit["config"]["order"][1]
                    and tail["cursor"]["adam"] == 1,
                    "probe resume mismatch",
                )
                endpoint = fit["config"]["parent"]
            else:
                verify(scores["endpoints"][arm + "-F"] == ev_pin, "wrong endpoint")
                endpoint = pin
            verify(
                ev["binding"]["endpoint"] == endpoint
                and ev["binding"]["stage"] == ("J" if probe else "F")
                and set(ev["sites"]) == ({data.FIRST_DEV} if probe else set(data.plan.DEV)),
                "forecast origin",
            )
            ok = dict(strict=0, signed=0)
            for site, token in ev["sites"].items():
                folder = arm + "/eval/" + site
                station, _ = signed_report(read, folder, token)
                verify(station["binding"] == ev["binding"] and station["site"] == site, "wrong site")
                for mode, rec in station["modes"].items():
                    if "digest" in rec:
                        verify(digests[folder + "/" + mode + ".npz"] == rec["digest"], "wrong forecast")
                        ok[mode] += 1
            verify(ok == ev["success"], "success denominator")
            result["arms"][arm] = dict(
                fit=pin, eval=ev_pin, counts=ok, **{k: v for k, v in fit["summary"].items() if k != "coverage"}
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, required=True)
    p.add_argument("--nas", type=Path, required=True)
    p.add_argument("--job")
    p.add_argument("mode", choices=("progress", "complete", "preflight", "epoch"))
    a = p.parse_args()
    if a.mode in ("progress", "complete"):
        res = shipping(a.home, a.nas, complete=a.mode == "complete")
    else:
        res = check_package(a.home, a.nas, a.mode, a.job)
    print(json.dumps(res, sort_keys=True))
