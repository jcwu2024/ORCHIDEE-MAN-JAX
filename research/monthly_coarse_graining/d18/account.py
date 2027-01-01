"""Preflight and register diagnostics without submitting or changing any existing job."""

import ast
import datetime
import fcntl
import json
import re
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deploy import DEP, KEY, OLD, OUT, REL, TP, git, sha, verify, write

LIMITS = {"r90": (3, 7.20), "r91": (2, 4.80)}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def pins():
    mod = ast.parse((Path(REL) / "frozen.py").read_text())
    return next(ast.literal_eval(n.value) for n in mod.body if isinstance(n, ast.Assign) and n.targets[0].id == "PIN")


def read(p):
    verify(p.resolve(strict=True) == p and p.is_file(), str(p))
    return p.read_bytes()


def approved(rev):
    hours, cap = LIMITS[rev]
    return dict(
        cwd=str(TP / rev),
        partition="gnall",
        command=f"sbatch --time=0{hours}:00:00 {REL}/diagnose.sh",
        hours=hours,
        nodes=1,
        cpu=4,
        gpu=1,
        rate=2.4,
        cap_cny=cap,
        single_attempt=True,
        requeue=False,
    )


def check(doc, release, rev):
    wd = TP / rev
    verify(
        doc["releases"][rev] == release
        and release["path"] == str(wd)
        and git("rev-parse", release["mirror_ref"]) == release["commit"],
        "registration",
    )
    verify(sha(read(wd / "checks.sha256")) == release["checks"], "checks")
    verify(sha(read(OLD / "routes/receipt.json")) == release["data_sha256"], "release")
    for name, expected in pins().items():
        verify(sha(read(OLD / "fit-01" / name)) == expected, "frozen " + name)
    roles = json.loads(read(OLD / "routes/receipt.json"))
    for label, count in (("train", 535), ("validation", 67)):
        verify(
            sha(read(OLD / "routes" / (label + ".json.gz"))) == roles[label]["sha256"]
            and roles[label]["summary"]["sites"] == count,
            "route " + label,
        )
    check_pair = json.loads(read(OUT / "pair-02/paired.json"))
    group = check_pair["groups"][0]
    verify(
        group["aligned"]
        and group["rows"] == 40
        and not any(group["failures"].values())
        and sha(read(OUT / "pair-02" / group["path"])) == group["sha256"],
        "missing CPU alignment",
    )
    checked = json.loads(read(OUT / "replay-03/raw.json"))
    verify(
        checked["step"] == 1922
        and checked["size"] == 2
        and checked["updates"] == 0
        and not any(checked["errors"])
        and checked["archive"]["events"],
        "no frozen CPU sample",
    )
    print("verified", release["commit"], approved(rev), group["alignment"], checked["g"]["norm"])


def main():
    wd = Path.cwd()
    rev = wd.name
    verify(
        socket.gethostname().split(".")[0] in ("ibtest01", "ibtest02", "ibtest03", "ibtest04")
        and sys.flags.isolated
        and not sys.flags.optimize
        and rev in LIMITS
        and wd == TP / rev,
        "location",
    )
    mode = sys.argv[1]
    reg = DEP / "registry.json"
    release = json.loads(read(wd / "registration.json"))["release"]
    if mode == "check":
        current = json.loads(read(reg))[KEY]
        check(current, release, rev)
        jobs = current.get("jobs", {})
        verify(rev not in jobs and not (TP / (rev + ".attempt")).exists(), "attempted")
        if rev == "r91":
            verify(jobs["r90"]["closed"]["missing"] and jobs["r90"]["closed"]["terminal"], "no recovery need")
            verify(
                jobs["r90"]["job"] == "17875071"
                and jobs["r90"]["closed"]["state"] == "FAILED"
                and jobs["r90"]["closed"]["missing"] == ["best", "replay", "repair", "later", "trace", "pilot"],
                "must only rerun missing stages",
            )
            verify(not list(OUT.glob("r90-17875071-*/runtime.json")), "a previous stage started")
            for source in (
                "process.py",
                "replay.py",
                "stability.py",
                "candidate.py",
                "frozen.py",
                "diagnostic.py",
                "metrics.py",
                "gradient.py",
            ):
                verify(
                    read(wd / REL / source) == read(TP / "r90" / REL / source) == read(TP / "r05" / REL / source),
                    "science changed",
                )
            smoke = json.loads(read(OUT / "cut-05/repair.json"))
            verify(smoke["prediction_gap"] == smoke["events_gap"] == smoke["components_gap"] == 0, "changed forward")
        return
    verify(mode in ("open", "close") and len(sys.argv) == 4 and re.fullmatch("[0-9]{7,10}", sys.argv[2]), "usage")
    job, before_sha = sys.argv[2:]
    with (DEP / ".registry.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        raw = read(reg)
        verify(sha(raw) == before_sha, "another registry change")
        db = json.loads(raw)
        sub = db[KEY]
        verify(sub["releases"][rev] == release, "registration")
        jobs = sub.setdefault("jobs", {})
        note = OUT / (f"account-{rev}-{mode}")
        if mode == "open":
            grant = approved(rev)
            attempt = read(TP / (rev + ".attempt")).decode().splitlines()
            verify(
                attempt[0] == grant["cwd"]
                and attempt[1] == grant["command"]
                and attempt[-1] == "Submitted batch job " + job
                and rev not in jobs,
                "attempt",
            )
            jobs[rev] = dict(grant=grant, job=job, release=rev, registered=now(), remaining_submissions=0)
        else:
            rec = jobs[rev]
            verify(rec["job"] == job and "closed" not in rec, "wrong job")
            close = json.loads(read(OUT / (rev + "-" + job + ".close.json")))
            verify(
                close["terminal"]
                and close["job"] == job
                and close["cpu"] == 4
                and close["gpus"] == 1
                and 0 <= close["seconds"] <= rec["grant"]["hours"] * 3600
                and abs(close["estimated_cny"] - 2.4 * close["seconds"] / 3600) < 1e-9,
                "resource accounting",
            )
            rec["closed"] = close
        write(Path(str(note) + ".before"), raw)
        db["updated_utc"] = now()
        new = (json.dumps(db, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
        pending = DEP / (".d18-" + job + "-" + mode + "-" + before_sha[:12] + ".pending")
        write(pending, new)
        pending.chmod(reg.stat().st_mode & 0o777)
        verify(read(reg) == raw, "concurrent update")
        pending.replace(reg)
        verify(read(reg) == new, "failed readback")
        write(
            Path(str(note) + ".json"),
            json.dumps(dict(sha256=sha(new), prior=before_sha, item=jobs[rev]), sort_keys=True).encode(),
        )
        print(rev, job, mode, sha(new))


if __name__ == "__main__":
    main()
