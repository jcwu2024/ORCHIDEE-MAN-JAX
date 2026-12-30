"""Explore1000 Lustre account evidence. No model, scheduler or login-node computation."""

import hashlib
import json
import os
import platform
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

RT = Path("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime")
ACCOUNT = "liwei"
RUN = {"kib": 2 * 2**20, "entries": 2000}
DEPLOY = {"kib": 3 * 2**20, "entries": 8000}  # Includes RUN, plus checkout, mirror and transfer.
# Eight full stations share one allocation. Bind the larger envelope in v3 receipts.
PAIRED_RUN = {"kib": 6 * 2**20, "entries": 8000}
PAIRED_DEPLOY = {"kib": 9 * 2**20, "entries": 15000}
COMMAND = ("/usr/bin/lfs", "quota", "-u", ACCOUNT, str(RT))
HEADER = "Filesystem kbytes quota limit grace files quota limit grace"


def require(ok, what):
    if not ok:
        raise ValueError(what)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def utc(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def seconds(token):
    """Unscaled lfs quota reports a remaining time, not the default grace period."""
    if token in ("-", "none", "0", "expired"):
        return None
    parts = re.fullmatch(r"(?:(\d+)w)?(?:(\d+)d)?(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", token)
    require(token and parts, "unknown Lustre grace")
    return sum(int(n or 0) * scale for n, scale in zip(parts.groups(), (604800, 86400, 3600, 60, 1)))


def dimension(fields, observed):
    used, soft, hard, grace = fields
    require(re.fullmatch(r"[0-9]+\*?", used) and soft.isdecimal() and hard.isdecimal(), "unknown Lustre limits")
    count, limit, ceiling = int(used.rstrip("*")), int(soft), int(hard)
    duration = seconds(grace)
    expiry = None if duration is None else observed + duration
    return dict(
        used=count,
        soft=limit,
        hard=ceiling,
        marked=used.endswith("*"),
        remaining=grace,
        expires_epoch=expiry,
        expires_utc=utc(expiry) if expiry is not None else None,
    )


def snapshot(raw, observed, defaults, *, prepare=False, paired=False):
    """Bind the unmodified, non-human-readable (-h absent) account report to cluster time before lfs."""
    require(type(observed) is int and observed > 0, "invalid cluster timestamp")
    lines = raw.decode("ascii").strip().splitlines()
    require(
        len(lines) >= 3
        and re.fullmatch(r"Disk quotas for usr liwei \(uid [0-9]+\):", lines[0].strip())
        and " ".join(lines[1].split()) == HEADER,
        "wrong quota owner, schema or units",
    )
    row = " ".join(lines[2:]).split()
    require(len(row) == 9 and row[0] == str(RT), "need one quota row for runtime")
    require(type(paired) is bool, "invalid budget profile")
    deploy, run = (PAIRED_DEPLOY, PAIRED_RUN) if paired else (DEPLOY, RUN)
    return dict(
        version=3 if paired else 2,
        account=ACCOUNT,
        command=list(COMMAND),
        observed_epoch=observed,
        observed_utc=utc(observed),
        raw_sha256=digest(raw),
        kib=dimension(row[1:5], observed),
        entries=dimension(row[5:], observed),
        prepare=prepare,
        project_budget=dict(deploy if prepare else run),
        default_grace_raw=defaults.decode("ascii"),
        default_grace_s=allowance(defaults),
    )


def allowance(defaults):
    match = re.fullmatch(r"Block grace time: (\S+); Inode grace time: (\S+)", defaults.decode("ascii").strip())
    require(match, "unknown default grace")
    return dict(kib=seconds(match[1]), entries=seconds(match[2]))


def authenticate(report, raw):
    observed = report["observed_epoch"]
    defaults = report["default_grace_raw"].encode("ascii")
    require(type(report["prepare"]) is bool, "bad capacity phase")
    expected = snapshot(raw, observed, defaults, prepare=report["prepare"], paired=report["version"] == 3)
    require(encode(report) == encode(expected), "quota does not match raw evidence")


def capacity(report, raw, *, now, horizon, disk, minimum=None):
    """Use the server clock. A zero hard limit is unset on this Lustre filesystem."""
    authenticate(report, raw)
    observed = report["observed_epoch"]
    require(type(horizon) is int and horizon > 0 and observed <= now <= observed + 120, "stale or future quota")
    avail = dict(kib=disk.f_bavail * disk.f_frsize // 1024, entries=disk.f_favail)
    require(disk.f_files > 0, "unknown filesystem entry budget")
    result = {}
    if minimum is not None:
        require(
            type(minimum) is dict
            and set(minimum) == set(report["project_budget"])
            and all(type(v) is int and v > 0 for v in minimum.values()),
            "invalid capacity floor",
        )
    for key, budget in report["project_budget"].items():
        if minimum is not None:
            budget = max(budget, minimum[key])
        info = report[key]
        used, soft, hard = (info[k] for k in ("used", "soft", "hard"))
        require(avail[key] >= budget, "insufficient filesystem " + key)
        require(not hard or used + budget <= hard, "insufficient hard " + key)
        over = soft and used > soft
        timer = info["expires_epoch"]
        if over or info["marked"] or (soft and used == soft and timer is not None):
            require(soft and used >= soft and timer and timer > now + horizon, "expired or insufficient grace " + key)
        elif soft and used + budget > soft:
            # A first crossing starts a new timer. Do not restart an already exhausted timer.
            period = report["default_grace_s"][key]
            require(info["remaining"] == "-" and period and period > horizon, "unverified crossing " + key)
        result[key] = dict(
            **info,
            hard_available=hard - used if hard else None,
            physical_available=avail[key],
            project_budget=budget,
            projected=used + budget,
        )
    return result


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def publish(path, raw):
    """Publish by hard link on the destination filesystem, also when ranks observe identical data."""
    with tempfile.TemporaryDirectory(dir=path.parent, prefix="quota-probe-") as folder:
        tmp = Path(folder) / "probe"
        with tmp.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        require(not path.is_symlink() and path.read_bytes() == raw, "changed quota evidence")


def receipt(out, pin):
    path = out / ("capacity-" + pin + ".json")
    require(not path.is_symlink(), "unexpected quota link")
    buf = path.read_bytes()
    require(digest(buf) == pin, "capacity digest")
    report = json.loads(buf)
    sha = report["raw_sha256"]
    require(re.fullmatch("[a-f0-9]{64}", sha), "quota digest")
    src = out / ("quota-" + sha + ".txt")
    require(not src.is_symlink(), "unexpected raw link")
    return report, src.read_bytes()


def capture(out, horizon, *, prepare=False, paired=False):
    env = dict(os.environ, LC_ALL="C")
    observed = int(time.time())
    raw = subprocess.check_output(COMMAND, env=env, timeout=30)
    pin = digest(raw)
    defaults = subprocess.check_output(["/usr/bin/lfs", "quota", "-t", "-u", str(RT)], env=env, timeout=30)
    if prepare:
        report = snapshot(raw, observed, defaults, prepare=True, paired=paired)
        capacity(report, raw, now=int(time.time()), horizon=horizon, disk=os.statvfs(out.parent))
        out.mkdir()
    publish(out / ("quota-" + pin + ".txt"), raw)
    report = snapshot(raw, observed, defaults, prepare=prepare, paired=paired)
    buf = encode(report)
    token = digest(buf)
    publish(out / ("capacity-" + token + ".json"), buf)
    actual = capacity(*receipt(out, token), now=int(time.time()), horizon=horizon, disk=os.statvfs(out))
    print("CAPACITY", token, report["observed_utc"], horizon, json.dumps(actual, sort_keys=True), flush=True)
    return token


if __name__ == "__main__":
    import sys

    require(
        sys.argv[2:] in ([], ["--prepare"]) and len(sys.argv) > 1 and re.fullmatch("[0-9a-f]{64}", sys.argv[1]),
        "need plan SHA-256",
    )
    prepare = len(sys.argv) == 3
    out = RT / "outputs/research" / ("compact-supply-" + sys.argv[1][:12])
    require(
        Path.cwd() == (RT if prepare else out)
        and out == out.resolve()
        and re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0])
        and len(os.sched_getaffinity(0)) == 1
        and not os.getenv("SLURM_JOB_ID"),
        "test node only",
    )
    capture(out, 1800 if prepare else 1200, prepare=prepare)
