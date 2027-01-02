"""Bind the two explicitly limited D18-E01 allocations. No submission or requeue path."""

import fcntl
import json
import re
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from account import now, pins, read
from deploy import DEP, EVAL, KEY, OLD, OUT, REL, TP, git, sha, verify, write
from eval_pins import FIT, PINS, TOL

LIMITS = {"r01": (3, 7.2), "r02": (2, 4.8)}


def grant(rev):
    hours, cap = LIMITS[rev]
    return dict(
        cwd=str(TP / rev),
        partition="gnall",
        command=f"sbatch --time=0{hours}:00:00 {REL}/eval-d18.sh",
        limit=f"0{hours}:00:00",
        hours=hours,
        nodes=1,
        cpu=4,
        gpu=1,
        rate=2.4,
        cap_cny=cap,
        single_attempt=True,
        requeue=False,
    )


def encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def smoke(doc, rel):
    for rev, r in doc["releases"].items():
        if not rev.startswith("r8") or r["commit"] != rel["commit"] or r["checks"] != rel["checks"]:
            continue
        path = OUT / (rev + "-smoke") / "smoke.json"
        if not path.exists():
            continue
        receipt = json.loads(read(path))
        proof = receipt["payload"]
        verify(
            receipt["sha256"] == sha(encode(proof))
            and proof["epochs"] == [2, 3]
            and proof["updates"] == 0
            and proof["reopened"] == 2
            and len(proof["alignment"]) == 2
            and max(proof["alignment"]) <= TOL
            and [len(proof["tail"][g]) for g in ("validation", "train")] == [3, 7],
            "bad CPU proof",
        )
        return dict(path=str(path), sha256=sha(read(path)), binding=proof["binding"])
    raise ValueError("no corresponding small test")


def transaction(rev, doc, release):
    jobs = doc.get("jobs", {})
    verify(
        doc["budget"]["total_CNY"] == 12.0 and not any("closed" not in j for j in jobs.values()) and rev not in jobs,
        "pending or duplicate",
    )
    if rev == "r01":
        verify(not jobs, "previous allocation")
    if rev == "r02":
        first = jobs["r01"]["closed"]
        verify(first["terminal"] and first["missing"] and first["estimated_cny"] <= 7.20, "no repair authorized")
        task = dict(missing=first["missing"], previous=first["job"])
        evidence = encode(dict(payload=task, sha256=sha(encode(task))))
        path = TP / rev / "missing.json"
        if not path.exists():
            write(path, evidence)
        verify(read(path) == evidence, "changed recovery list")
    if rev in LIMITS:
        return smoke(doc, release)


def main():
    wd = Path.cwd()
    rev = wd.name
    verify(
        EVAL
        and sys.flags.isolated
        and not sys.flags.optimize
        and re.fullmatch("ibtest0[1-4]", socket.gethostname().split(".")[0])
        and wd == TP / rev
        and OUT.resolve(strict=True) == OUT,
        "location",
    )
    mode = sys.argv[1]
    registry = DEP / "registry.json"
    release = json.loads(read(wd / "registration.json"))["release"]
    if mode == "check":
        doc = json.loads(read(registry))[KEY]
        verify(
            doc["releases"][rev] == release
            and release["path"] == str(wd)
            and git("rev-parse", release["mirror_ref"]) == release["commit"]
            and sha(read(wd / "checks.sha256")) == release["checks"],
            "wrong release",
        )
        verify(not (OUT / (rev + "-full")).exists() and not (TP / (rev + ".attempt")).exists(), "used directory")
        for name, key in PINS.items():
            verify(sha(read(FIT / name)) == key, name)
        for name in ("binding.json", "normalization.json"):
            verify(sha(read(OLD / "fit-01" / name)) == pins()[name], name)
        seal = read(OLD / "routes/receipt.json")
        verify(sha(seal) == release["data_sha256"], "routes")
        for g, n in (("train", 535), ("validation", 67)):
            info = json.loads(seal)[g]
            verify(
                info["sha256"] == sha(read(OLD / "routes" / (g + ".json.gz"))) and info["summary"]["sites"] == n,
                "group",
            )
        proof = transaction(rev, doc, release)
        print("verified", release["commit"], rev, proof, grant(rev) if rev in LIMITS else "free test")
        return
    job, before = sys.argv[2:]
    verify(rev in LIMITS and mode in ("open", "close") and re.fullmatch("[0-9]{7,10}", job), "transaction")
    with (DEP / ".registry.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        raw = read(registry)
        verify(sha(raw) == before, "concurrent registration")
        db = json.loads(raw)
        doc = db[KEY]
        verify(doc["releases"][rev] == release, "unregistered")
        jobs = doc.setdefault("jobs", {})
        g = grant(rev)
        if mode == "open":
            proof = transaction(rev, doc, release)
            attempt = read(TP / (rev + ".attempt")).decode().splitlines()
            verify(attempt[:2] == [str(wd), g["command"]] and attempt[-1] == "Submitted batch job " + job, "attempt")
            jobs[rev] = dict(
                job=job,
                grant=g,
                release=rev,
                commit=release["commit"],
                registered=now(),
                smoke=proof,
                remaining_submissions=0,
            )
        else:
            item = jobs[rev]
            verify("closed" not in item and item["job"] == job and item["grant"] == g, "wrong job")
            close = json.loads(read(OUT / (rev + "-" + job + ".close.json")))
            verify(
                close["terminal"]
                and close["job"] == job
                and close["cpu"] == 4
                and close["gpus"] == 1
                and close["cwd"] == str(wd)
                and close["limit"] == g["limit"]
                and close["updates"] == 0
                and 0 <= close["seconds"] <= 3600 * g["hours"]
                and abs(close["seconds"] * g["rate"] / 3600 - close["estimated_cny"]) < 1e-9,
                "accounting",
            )
            item["closed"] = close
            verify(sum(it["closed"]["estimated_cny"] for it in jobs.values()) <= 12, "ceiling")
        db["updated_utc"] = now()
        note = OUT / ("account-" + rev + "-" + mode)
        write(note.with_suffix(".before"), raw)
        new = (json.dumps(db, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
        pending = DEP / (".d18eval-" + job + "-" + mode + "-" + before[:12] + ".pending")
        write(pending, new)
        pending.chmod(registry.stat().st_mode & 0o777)
        verify(read(registry) == raw, "concurrent update")
        pending.replace(registry)
        verify(read(registry) == new, "registry readback")
        write(note.with_suffix(".json"), encode(dict(prior=before, sha256=sha(new), item=jobs[rev])))
        print(rev, job, mode, sha(new))


if __name__ == "__main__":
    main()
