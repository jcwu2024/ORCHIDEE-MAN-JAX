"""Pull sealed D15 stages only. No job control. Verify and recover from NAS without a device."""

import argparse
import csv
import hashlib
import io
import json
import re
import shlex
import shutil
import subprocess
import tarfile
import time
from dataclasses import asdict
from pathlib import Path, PurePosixPath

import numpy as np

from . import canopy_archive, canopy_inputs
from . import d15_plan as plan
from . import d15_train as train
from . import succession_plan as prior
from .canopy_closeout import signed_report
from .delivery_capture import sha, verify
from .succession_receive import write_once
from .succession_restore import restore

BASE = "6612ad70a58e62fa7a19625cf541330109a8c1fb"
PROOF = "fcc484d024d6403486d41507e1467159fd1e28e5cc529605624258b71bc139f8"
SCRIPT = "20ea53f25b2fc25e8be98017862430644dc6b0109d4ce9c0d559057114ac5bae"
JOBS = ("17804156",)
TRIAL = "check-02"
OUT = "outputs/research/" + plan.TAG + "/"
RUN = OUT + "train-01/"
TP = "transfer/" + plan.TAG + "/"
GROUPS = ("preflight", *plan.STAGES, "results")
META = dict(campaign=plan.TAG, execution=BASE, proof=PROOF, script=SCRIPT)
digest = plan.pool.digest


def paths(key):
    if key == "preflight":
        return [
            OUT + "check-01.log",
            OUT + TRIAL + ".log",
            OUT + TRIAL,
            *(
                TP + k
                for k in ("train-d15.sh", "identity.txt", "approved.txt", "submitted-new", "v01.bundle", "v02.bundle")
            ),
        ]
    if key == "results":
        return [
            RUN + "finished.json",
            *(RUN + "start-" + j + ".json" for j in JOBS),
            *(TP + "d15-" + j + "." + ext for j in JOBS for ext in ["out", "err"]),
        ]
    verify(key in plan.STAGES, "unregistered stage")
    return [RUN + key]


def command(key):
    """An inactive, signed stage can be copied while the next one is running."""
    rt = plan.RT.as_posix()
    cmd = (
        f'set -eu; cd {rt}; test "$(pwd -P)" = "{rt}"; test "$(hostname -s)" = ibtest03; '
        f'printf "%s  %s\\n" {PROOF} {OUT}{TRIAL}/ready.json {SCRIPT} {TP}train-d15.sh | sha256sum -c - >&2; '
        f'test "$(cat {TP}identity.txt)" = "{BASE} {SCRIPT}"; '
    )
    if key in plan.STAGES:
        cmd += f"test -f {RUN}{key}/fit/release/complete.json; "
        if key.startswith("A"):
            cmd += f"test -f {RUN}{key}/eval/release/complete.json; test -f {RUN}{key}/selection.json; "
    cmd += "set -- " + shlex.join(paths(key)) + "; "
    cmd += 'for p in "$@"; do test -e "$p"; test "$(readlink -f "$p")" = "$PWD/$p"; done; exec tar -cf - -- "$@"'
    return [
        "ssh",
        "-T",
        "-n",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=30",
        "-o",
        "ServerAliveInterval=25",
        "-o",
        "ServerAliveCountMax=5",
        "test03",
        cmd,
    ]


def members(path, key):
    seen, files = set(), {}
    with tarfile.open(path, "r:") as pack:
        for m in pack:
            name = m.name
            unix = PurePosixPath(name)
            verify(
                re.fullmatch("[0-9a-zA-Z_./-]+", name)
                and str(unix) == name
                and ".." not in unix.parts
                and any(name == p or name.startswith(p + "/") for p in paths(key))
                and name.casefold() not in seen,
                "unsafe or duplicate member",
            )
            seen.add(name.casefold())
            if m.isdir():
                continue
            verify(m.isreg() and 0 <= m.size < 32 * 2**20, "unexpected member")
            with pack.extractfile(m) as f:
                files[name] = dict(bytes=m.size, sha256=hashlib.file_digest(f, "sha256").hexdigest())
    verify(all(any(k == r or k.startswith(r + "/") for k in files) for r in paths(key)), "missing item")
    if key == "preflight":
        verify(
            files[OUT + TRIAL + "/ready.json"]["sha256"] == PROOF and files[TP + "train-d15.sh"]["sha256"] == SCRIPT,
            "wrong run",
        )
    return files


def receive(home, nas, key):
    verify(home.is_absolute() and home.name == "d15_20261230" and home.resolve() == home, "campaign")
    verify(nas.is_absolute() and nas.resolve() == nas.parent.resolve() / plan.TAG, "archive")
    base, dst = home / "archive" / key, nas.resolve() / key
    for d, n in [(base, 32), (dst, 2)]:
        verify(d.resolve() == d, "unexpected link")
        d.mkdir(parents=True, exist_ok=True)
        verify(shutil.disk_usage(d).free > n * 2**30, "storage margin")
    target = base / (key + ".tar")
    index = base / (key + ".members.json")
    if not target.exists():
        verify(not index.exists(), "missing tar")
        tmp = target.with_suffix(f".{time.time_ns()}.partial")
        t = time.monotonic()
        cmd = command(key)
        with tmp.open("xb") as stream:
            subprocess.run(cmd, stdout=stream, check=True, timeout=1800)
        record = dict(
            **META,
            stage=key,
            command=cmd,
            wall_s=time.monotonic() - t,
            bytes=tmp.stat().st_size,
            sha256=digest(tmp),
            members=members(tmp, key),
        )
        tmp.rename(target)
        write_once(index, record)
    rec = plan.jread(index)
    verify(
        rec["stage"] == key and rec["sha256"] == digest(target) and all(rec[k] == v for k, v in META.items()),
        "existing stage",
    )
    files = {p.name: canopy_archive.copy(p, dst / p.name, digest(p)) for p in (target, index)}
    write_once(dst / (key + ".json"), dict(**META, stage=key, files=files))
    print("received", key, round(rec["wall_s"], 2), rec["bytes"], len(rec["members"]), flush=True)


def state(buf, count, phase):
    """P has a constant rate. A adds a separate Adam schedule counter at the end."""
    with np.load(io.BytesIO(buf), allow_pickle=False) as z:
        n, rem = divmod(len(z.files) - 1 - int(phase == "A"), 3)
        verify(n == 29 and rem == 0 and z.files == [f"leaf{i}" for i in range(len(z.files))], "state schema")
        a = [z[k] for k in z.files]
    for i in [n] if phase == "P" else [n, -1]:
        verify(a[i].shape == () and a[i].dtype.kind == "i" and int(a[i]) == count, "Adam or cosine cursor")
    for x, y, v in zip(a[:n], a[n + 1 : 2 * n + 1], a[2 * n + 1 : 3 * n + 1], strict=True):
        verify(
            x.shape == y.shape == v.shape
            and x.dtype == y.dtype == v.dtype == np.float64
            and all(np.isfinite(i).all() for i in [x, y, v])
            and np.all(v >= 0),
            "invalid optimizer tensor",
        )
    verify(sum(x.size for x in a[:n]) == 80616, "architecture")
    return dict(
        state=sha(buf),
        count=count,
        weights=sha(b"".join(x.tobytes() for x in a[:n])),
        moments=sha(b"".join(x.tobytes() for x in a[n:])),
        leaves=len(a),
    )


def endpoint(read, key, ready, parent, index, pilot, selected, files, prefix):
    fit, pin = signed_report(read, "fit/release")
    cfg = fit["config"]
    spec, order = plan.schedule(key, pilot)
    prev = plan.prev(key, pilot)
    jobs = [None] if pilot else JOBS
    verify(
        cfg["identity"] == ready["identity"]
        and cfg["key"] == key
        and cfg["pilot"] == pilot
        and cfg["run"] == (TRIAL if pilot else "train-01")
        and cfg["order"] == order
        and cfg["schedule"] == asdict(spec)
        and fit["runtime"]["job"] in jobs
        and fit["runtime"]["proof"] == (None if pilot else PROOF),
        "execution binding",
    )
    if prev:
        verify(
            parent["key"] == prev and cfg["parent"] == parent["fit"] and cfg["weights"] == parent["weights"], "parent"
        )
    else:
        verify(cfg["parent"] is None and cfg["weights"] == ready["identity"]["random"], "initialization")
    if prev and prev[0] == key[0]:
        verify(cfg["moments"] == parent["moments"] and cfg["initial"] == parent["adam"], "reset Adam")
    else:
        verify(cfg["initial"] == 0, "wrong phase boundary")
    rows, link, count = [], None, cfg["initial"]
    lookup = prior.shard_map(index)
    selected.add("fit/batch-001.json")
    selected.add(f"fit/batch-{len(order):03}.json")
    for i in range(1, len(order) + 1):
        raw = read(f"fit/batch-{i:03}.json")
        row = json.loads(raw)
        count = train.validate(row, cfg, i, count, link, index, lookup)
        verify(
            row["job"] in jobs
            and re.fullmatch(f"state-{i:03}-[0-9]+.npz", row["file"])
            and files[prefix + "fit/" + row["file"]]["sha256"] == row["state"],
            "checkpoint identity",
        )
        rows.append(row)
        link = sha(raw)
    summary = train.summary(rows, spec)
    verify(
        fit["summary"] == summary
        and fit["adam"] == count
        and fit["updates"] == count - cfg["initial"]
        and fit["last"] == link,
        "coverage or final checkpoint",
    )
    final = "fit/" + rows[-1]["file"]
    selected.add(final)
    restored = state(read(final), count, key[0])
    verify(restored["state"] == rows[-1]["state"], "final tensors")
    result = dict(
        key=key,
        fit=pin,
        order=sha(plan.data.encoded(order)),
        initial=cfg["initial"],
        adam=count,
        updates=fit["updates"],
        weights=fit["weights"],
        moments=fit["moments"],
        restored=restored,
        summary={k: v for k, v in summary.items() if k != "coverage"},
        failures={s: c for s, c in summary["coverage"].items() if c < spec.years // spec.step_years},
    )
    if pilot:
        verify(ready["stages"][key] == pin and not result["failures"], "wrong trial")
    if key.startswith("A"):
        ev, h = signed_report(read, "eval/release")
        binding = ev["binding"]
        sites = {plan.data.FIRST_DEV} if pilot else set(plan.data.plan.DEV)
        verify(
            set(ev["sites"]) == sites
            and binding["identity"] == ready["identity"]
            and binding["endpoint"] == pin
            and ev["runtime"]["job"] in jobs
            and binding["key"] == key
            and binding["weights"] == fit["weights"]
            and binding["moments"] == fit["moments"],
            "evaluation",
        )
        counts = dict(strict=0, signed=0)
        for s, tok in ev["sites"].items():
            folder = "eval/" + s
            station, _ = signed_report(read, folder, tok)
            verify(
                station["binding"] == binding
                and station["site"] == s
                and set(station["modes"]) == (set() if s == plan.data.MISSING else set(counts)),
                "station binding",
            )
            for mode, item in station["modes"].items():
                if "digest" in item:
                    verify(files[prefix + folder + "/" + mode + ".npz"]["sha256"] == item["digest"], "forecast")
                    counts[mode] += 1
        verify(counts == ev["success"] and "stations" in ev["tables"], "forecast counts")
        for name, tok in ev["tables"].items():
            path = "eval/release/" + name + ".tsv"
            selected.add(path)
            raw = read(path)
            verify(sha(raw) == tok, "table hash")
            if name == "stations":
                scores = list(csv.DictReader(io.StringIO(raw.decode()), delimiter="\t"))
                verify(
                    len(scores) == 4 * len(sites)
                    and {x["site"] for x in scores} == sites
                    and {x["model"] for x in scores} == {key},
                    "table scope",
                )
                if not pilot:
                    verify(plan.selection(scores) == ev["selection"], "selection or strict failure penalty")
        if pilot:
            verify(h == ready["evaluation"] and fit["runtime"]["restored"] == 1, "resume")
        else:
            choice = json.loads(read("selection.json"))
            current = dict(key=key, fit=pin, eval=h, **ev["selection"])
            verify(
                choice["last"] == current == choice["history"][-1] and choice["best"] == plan.rank(choice["history"]),
                "rank",
            )
        result.update(eval=h, success=counts, selection=ev["selection"], tables=ev["tables"], eval_s=ev["wall_s"])
    return result


def recover(nas, key, target, pin=None):
    root = nas / key
    manifest = root / (key + ".json")
    if pin:
        plan.data.checked(manifest, pin)
    info = plan.jread(manifest)
    archive = root / (key + ".tar")
    verify(
        all(info[k] == v for k, v in META.items())
        and info["stage"] == key
        and set(info["files"]) == {key + ".tar", key + ".members.json"},
        "archive identity",
    )
    for file, row in info["files"].items():
        verify(plan.data.checked(root / file, row["sha256"]).stat().st_size == row["bytes"], "size")
    rec = plan.jread(root / (key + ".members.json"))
    verify(rec["members"] == members(archive, key) and digest(archive) == rec["sha256"], "NAS member readback")
    dst = target / key
    tmp = target / f"pending-{time.time_ns()}"
    verify(target.resolve() == target and not dst.exists(), "new recovery folder required")
    tmp.mkdir(parents=True)
    with tarfile.open(archive, "r:") as pack:
        selected = set()
        read = restore(pack, rec, "", tmp, selected)
        if key == "results":
            selected.add(RUN + "finished.json")
            finish = json.loads(read(RUN + "finished.json"))
            verify(finish["job"]["job"] in JOBS and finish["best"] == plan.rank(finish["history"]), "finish")
            item = dict(finish=finish)
        else:
            pilot = key == "preflight"
            if pilot:
                loc = OUT + TRIAL + "/"
                buf = restore(pack, rec, loc, tmp, {"ready.json"})("ready.json")
                verify(read(TP + "approved.txt").decode().split()[:3] == [TRIAL, PROOF, BASE], "approval")
            else:
                buf = (target / "preflight/ready.json").read_bytes()
            verify(sha(buf) == PROOF, "trial digest")
            ready = json.loads(buf)
            verify(ready["git"] == BASE and ready["contract"] == plan.CONTRACT, "contract")
            index = canopy_inputs.catalogue(nas.parent / plan.data.TAG / "transport/data", prior.d11.SHARDS)
            parent = None
            checks = {}
            for k in plan.TRIAL if pilot else [key]:
                prev = plan.prev(k, pilot)
                if not pilot and prev:
                    parent = plan.jread(target / prev / "verified.json")
                prefix = (OUT + TRIAL + "/" if pilot else RUN) + k + "/"
                local = tmp / k if pilot else tmp
                selected = {
                    f"{act}/release/{name}.json"
                    for act in (["fit", "eval"] if k[0] == "A" else ["fit"])
                    for name in ("run", "complete")
                }
                if not pilot and k[0] == "A":
                    selected.add("selection.json")
                read = restore(pack, rec, prefix, local, selected)
                parent = endpoint(read, k, ready, parent, index, pilot, selected, rec["members"], prefix)
                verify(all((local / s).is_file() for s in selected), "recovery")
                checks[k] = parent
            item = dict(checks=checks) if pilot else checks[key]
    item["archive"] = dict(
        manifest=digest(manifest), size=sum(v["bytes"] for v in info["files"].values()), members=len(rec["members"])
    )
    write_once(tmp / "verified.json", item)
    tmp.rename(dst)
    print("restored", key, item["archive"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=GROUPS)
    p.add_argument("--home", type=Path, required=True)
    p.add_argument("--nas", type=Path, required=True)
    p.add_argument("--recover-only", action="store_true")
    a = p.parse_args()
    if not a.recover_only:
        receive(a.home, a.nas, a.group)
    recover(a.nas, a.group, a.home / "review")
