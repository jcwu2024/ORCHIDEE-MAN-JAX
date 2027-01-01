"""One GPU allocation, one immutable job ID. This module has no submission path."""

import datetime
import fcntl
import json
import re
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from account import pins, read
from deploy import DEP, FIT, KEY, OLD, OUT, REL, TP, git, sha, verify, write

COMMAND = "sbatch --time=06:59:00 " + REL + "/fit-d18.sh"
GRANT = dict(
    command=COMMAND,
    cwd=str(TP / "r01"),
    partition="gnall",
    nodes=1,
    gpu=1,
    cpu=4,
    limit="06:59:00",
    rate=2.40,
    cap_cny=16.8,
    single_attempt=True,
    requeue=False,
)


def verified_smoke(doc, current):
    for rev, rel in doc["releases"].items():
        if rev == current["rev"] or rel["commit"] != current["commit"] or rel["checks"] != current["checks"]:
            continue
        path = OUT / (rev + "-smoke") / "smoke.json"
        if not path.exists():
            continue
        data = json.loads(read(path))
        payload = data["payload"]
        verify(
            data["sha256"] == sha(json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()),
            "smoke seal",
        )
        verify(
            payload["prefix"]["used"] == 4
            and payload["second"]["cursor"] == 2
            and payload["validation"]["passed"] == 1
            and not payload["promotable"]
            and sum(payload["mask"]) == 23,
            "invalid CPU evidence",
        )
        return dict(path=str(path), sha256=sha(read(path)))
    raise ValueError("missing matched CPU evidence")


def check(wd, doc, release):
    verify(
        doc["releases"][wd.name] == release
        and release["path"] == str(wd)
        and git("rev-parse", release["mirror_ref"]) == release["commit"]
        and sha(read(wd / "checks.sha256")) == release["checks"],
        "source binding",
    )
    verify(sha(read(OLD / "routes/receipt.json")) == release["data_sha256"], "route seal")
    for file, expected in pins().items():
        verify(sha(read(OLD / "fit-01" / file)) == expected, "D17 pin " + file)
    roles = json.loads(read(OLD / "routes/receipt.json"))
    for group, count in (("train", 535), ("validation", 67)):
        verify(
            sha(read(OLD / "routes" / (group + ".json.gz"))) == roles[group]["sha256"]
            and roles[group]["summary"]["sites"] == count,
            "domain",
        )
    verify(
        not doc.get("jobs") and not (OUT / "run-01").exists() and not (TP / "r01.attempt").exists(), "already attempted"
    )
    print("D18-01 checked", wd, release["commit"], GRANT)
    if wd.name == "r01":
        print(verified_smoke(doc, release))


def main():
    wd = Path.cwd()
    verify(
        FIT
        and sys.flags.isolated
        and not sys.flags.optimize
        and socket.gethostname().split(".")[0] in ("ibtest01", "ibtest02", "ibtest03", "ibtest04")
        and wd.parent == TP
        and wd.resolve() == wd
        and OUT.resolve(strict=True) == OUT,
        "execution scope",
    )
    registry = DEP / "registry.json"
    release = json.loads(read(wd / "registration.json"))["release"]
    mode = sys.argv[1]
    if mode == "check":
        return check(wd, json.loads(read(registry))[KEY], release)
    job, before = sys.argv[2:]
    verify(wd.name == "r01" and mode in ("open", "close") and re.fullmatch("[0-9]{7,10}", job), "transaction")
    with (DEP / ".registry.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        raw = read(registry)
        verify(sha(raw) == before, "registry changed")
        db = json.loads(raw)
        sub = db[KEY]
        verify(sub["releases"]["r01"] == release and sub["budget"]["total_CNY"] == 16.8, "release or grant")
        jobs = sub.setdefault("jobs", {})
        stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if mode == "open":
            attempt = read(TP / "r01.attempt").decode().splitlines()
            verify(
                not jobs and attempt[:2] == [str(wd), COMMAND] and attempt[-1] == "Submitted batch job " + job,
                "submission",
            )
            jobs["r01"] = dict(
                registered=stamp,
                job=job,
                release="r01",
                commit=release["commit"],
                grant=GRANT,
                smoke=verified_smoke(sub, release),
                remaining_submissions=0,
            )
        else:
            rec = jobs["r01"]
            verify("closed" not in rec and rec["job"] == job and rec["grant"] == GRANT, "terminal receipt")
            close = json.loads(read(OUT / ("fit-" + job + ".close.json")))
            verify(
                close["terminal"]
                and close["job"] == job
                and close["cpu"] == 4
                and close["gpus"] == 1
                and close["cwd"] == str(wd)
                and close["limit"] == GRANT["limit"]
                and abs(close["seconds"] * 2.4 / 3600 - close["estimated_cny"]) < 1e-9,
                "actual cost",
            )
            rec["closed"] = close
        name = OUT / ("account-" + mode)
        write(name.with_suffix(".before"), raw)
        db["updated_utc"] = stamp
        new = (json.dumps(db, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
        pending = DEP / (".d18fit-" + mode + "-" + job + "-" + before[:12] + ".pending")
        write(pending, new)
        pending.chmod(registry.stat().st_mode & 0o777)
        verify(read(registry) == raw, "concurrent registration")
        pending.replace(registry)
        verify(read(registry) == new, "registry readback")
        write(
            name.with_suffix(".json"),
            json.dumps(dict(prior=before, sha256=sha(new), item=jobs["r01"]), sort_keys=True).encode(),
        )
        print("r01", job, mode, sha(new))


if __name__ == "__main__":
    main()
