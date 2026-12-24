"""Hash-bound, offline CPU teacher tasks. No scheduler call and no holdout access.

The local packer verifies initial conditions and shares the exact first n
five-year meteorological blocks per station, even if several arms are requested.
An array element is one complete arm. A five-year block is its recovery unit.
Only the D5 pilot allowlist can be packed or executed.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time, time

import numpy as np

from . import multisoil_common as common
from . import multisoil_input as inputs
from . import multisoil_labels as labels
from . import multisoil_physical as physical
from . import teacher50_run as blocks
from . import teacher50_store as store
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts

FORMAT = "d5-physical-cpu-v1"
SOURCES = (*labels.SOURCES, "multisoil_farm")
ROOT = Path("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime")
HERE = Path(__file__).resolve().parent


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE.parents[1], text=True).strip()


def array(plan, concurrency, minutes):
    """Render a fixed CPU array preview only. There is no submission path."""
    n = len(plan["jobs"])
    verify(1 <= concurrency <= n <= 1001 and 1 <= minutes <= 1440, "array dimensions")
    resources = [
        "--partition=cnall",
        "--nodes=1",
        "--ntasks=1",
        "--cpus-per-task=1",
        f"--array=0-{n - 1}%{concurrency}",
        f"--time={minutes}",
        "--no-requeue",
        "--output=pilot-%A_%a.out",
        "--error=pilot-%A_%a.err",
    ]
    return dict(
        options=resources,
        tasks=n,
        concurrent=concurrency,
        cores_per_task=1,
        max_cny_rounded_up=(n * minutes + 11) // 12 / 100,
    )


def validate(plan):
    verify(plan["format"] == FORMAT and plan["protocol"] == common.PLAN, "wrong campaign")
    verify(plan["physics"] == common.native.PHYSICS, "wrong physical tree")
    verify(re.fullmatch("[0-9a-f]{40}", plan["commit"]) is not None, "bad commit")
    verify(plan["last"] in store.ENDS and type(plan["last"]) is int, "last complete five-year block")
    sites = plan["stations"]
    jobs = plan["jobs"]
    verify(0 < len(jobs) <= 1001 and set(sites) == {j["site"] for j in jobs}, "station set")
    verify(len(jobs) == len({(j["site"], j["arm"]) for j in jobs}), "duplicate arm")
    for s, pin in sites.items():
        verify(s in common.SITES and re.fullmatch("[0-9a-f]{64}", pin), "unregistered site or missing digest")
        common.scope(s)
    for item in jobs:
        verify(item["arm"] in labels.ARMS, "unknown arm")


def manifest(path, pin):
    blob = path.read_bytes()
    verify(sha(blob) == pin, "plan digest")
    data = json.loads(blob)
    validate(data)
    return data


def pack(args):
    rev = git("rev-parse", "HEAD")
    verify(git("rev-parse", "HEAD:jax_orchidee") == common.native.PHYSICS, "physical tree")
    verify(
        not git(
            "status", "--porcelain", "--", "jax_orchidee", str(HERE.relative_to(HERE.parents[1])).replace(os.sep, "/")
        ),
        "commit code before packing",
    )
    dest = args.output
    verify(not dest.exists(), "immutable plan")
    jobs = []
    pins = {}
    for site in args.sites:
        common.scope(site)
        src = common.station(args.root, site) / "input-01"
        _, _, _, pin = inputs.load(src, site, last=args.last)
        pins[site] = pin
        jobs.extend(dict(site=site, arm=arm) for arm in args.arms)
    data = dict(
        format=FORMAT,
        protocol=common.PLAN,
        physics=common.native.PHYSICS,
        commit=rev,
        source=scripts(SOURCES),
        launcher=sha((HERE / "multisoil_node.sh").read_bytes()),
        last=args.last,
        stations=pins,
        jobs=jobs,
    )
    validate(data)
    dest.mkdir(parents=True)
    for site, pin in pins.items():
        src = common.station(args.root, site) / "input-01"
        out = dest / "inputs" / site
        out.mkdir(parents=True)
        selected = ["initial.npz", "run.json", "complete.json"] + [
            f"half-{e}.npz" for e in store.ENDS if e <= args.last
        ]
        for name in selected:
            verify((src / name).is_file() and not (src / name).is_symlink(), "ordinary file required")
            shutil.copyfile(src / name, out / name)
        inputs.load(out, site, last=args.last, digest=pin)
    write(dest / "plan.json", data)
    pin = sha((dest / "plan.json").read_bytes())
    manifest(dest / "plan.json", pin)
    print(
        json.dumps(
            dict(
                pin=pin,
                commit=rev,
                stations=len(pins),
                jobs=len(jobs),
                bytes=sum(p.stat().st_size for p in dest.rglob("*") if p.is_file()),
            )
        )
    )


def check_program(plan):
    verify(
        git("rev-parse", "HEAD") == plan["commit"] and git("rev-parse", "HEAD:jax_orchidee") == plan["physics"],
        "checkout changed",
    )
    verify(not git("diff", "--name-only", "HEAD", "--", "jax_orchidee"), "physical edits")
    verify(
        scripts(SOURCES) == plan["source"] and sha((HERE / "multisoil_node.sh").read_bytes()) == plan["launcher"],
        "task code differs",
    )


def dispatch(args):
    import psutil

    before = perf_counter(), process_time()
    epoch = time()
    p = psutil.Process()
    verify(args.cpu in p.cpu_affinity(), "CPU is not in the allowed allocation")
    p.cpu_affinity([args.cpu])
    plan = manifest(args.plan, args.pin)
    check_program(plan)
    verify(type(args.index) is int and 0 <= args.index < len(plan["jobs"]), "task index")
    task = plan["jobs"][args.index]
    site, arm = task["site"], task["arm"]
    last = plan["last"]
    if sys.platform.startswith("linux"):
        if not os.getenv("SLURM_JOB_ID"):
            verify(last == 1965 and len(plan["jobs"]) <= 2, "small test nodes only")
        else:
            verify(
                os.environ["SLURM_CPUS_PER_TASK"] == "1" and str(args.index) == os.environ["SLURM_ARRAY_TASK_ID"],
                "array index or core allocation",
            )
    import jax

    import jax_orchidee

    verify(Path(jax_orchidee.__file__).resolve().parents[1] == HERE.parents[1], "wrong JAX package")
    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled and not jax.config.jax_disable_jit, "CPU x64")
    token = plan["stations"][site]
    origin, days, _, _ = inputs.load(args.plan.parent / "inputs" / site, site, last=last, digest=token)
    link = labels.binding(site, arm, token, origin["params"], plan["source"])
    folder = args.output / str(args.index)
    folder.mkdir(parents=True, exist_ok=False)
    record = dict(
        plan=args.pin,
        site=site,
        njsc=common.scope(site),
        arm=arm,
        link=link,
        commit=plan["commit"],
        cpu=p.cpu_affinity(),
        start_epoch=epoch,
        blocks={},
        python=sys.version.split()[0],
        executable=sys.executable,
        platform=sys.platform,
        jax=jax.__version__,
        numpy=np.__version__,
        hostname=os.environ.get("HOSTNAME", os.environ.get("COMPUTERNAME", "")),
        environment={
            k: os.getenv(k)
            for k in (
                "SLURM_JOB_ID",
                "SLURM_ARRAY_TASK_ID",
                "JAX_ENABLE_X64",
                "OMP_NUM_THREADS",
                "JAX_PLATFORMS",
                "JAX_ENABLE_COMPILATION_CACHE",
                "PYTHONPATH",
            )
        },
    )
    write(folder / "start.json", record)
    try:
        init, met = jax.block_until_ready(jax.device_put((origin, days)))
        state, previous = origin["column"], token
        engine = physical.Kernels(record)
        existing = ()
        if args.resume is not None:
            old = args.resume / str(args.index)
            verify(not (old / "complete.json").exists(), "complete result already exists")
            prior = json.loads((old / "start.json").read_bytes())
            verify(
                prior["plan"] == args.pin and prior["link"] == link and prior["commit"] == plan["commit"],
                "resume identity",
            )
            existing = blocks.prefix(old / arm)
            verify(existing and existing[-1] <= last, "resume bounds")
        record["load"] = store.elapsed(before)
        for end in store.ENDS:
            if end > last:
                break
            t = perf_counter(), process_time()
            meta = blocks.header(link, end, previous)
            target = folder / arm / str(end)
            partial = folder / f"{end}.pending"
            if end in existing:
                oldblock = old / arm / str(end)
                expected = {"end.npz", "labels.npz", "run.json", "complete.json"}
                if end == 1965:
                    expected.add("day1.npz")
                verify(
                    {p.name for p in oldblock.iterdir()} == expected
                    and all(p.is_file() and not p.is_symlink() for p in oldblock.iterdir()),
                    "resume files",
                )
                member, fields, new, one = blocks.read_block(oldblock, meta)
                checks = blocks.check_block(fields, state, new, one, origin["seed"], meta)
                shutil.copytree(oldblock, partial)
                blocks.read_block(partial, meta, expected=member)
                target.parent.mkdir(exist_ok=True)
                partial.rename(target)
            else:
                fields, new, one, control = blocks.compute(init, met, jax.device_put(state), meta, engine, {})
                cost = store.elapsed(t)
                checks = blocks.check_block(fields, state, new, one, origin["seed"], meta)
                member = blocks.publish(partial, target, meta, fields, new, one, control, checks, cost)
            record["blocks"][str(end)] = dict(
                report=member, restored=end in existing, checks=checks, **store.elapsed(t)
            )
            print(site, arm, end, member, flush=True)
            state, previous = new, member
        verify(int(state.clock) == (last - 1960) * 17520, "final time")
        peak = p.memory_info().peak_wset / 2**20 if sys.platform == "win32" else linux_peak()
        record.update(end_epoch=time(), peak_mib=peak, **store.elapsed(before))
        check_program(plan)
        print("complete", store.seal(folder, record), record["wall_s"], flush=True)
    except BaseException as exc:
        write(folder / "failure.json", dict(reason=repr(exc), **store.elapsed(before)))
        raise


def linux_peak():
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def compare(a, b):
    verify(set(a) == set(b) and len(a) > 0, "fields")
    values, errors, high, zeros = 0, 0, 0.0, 0
    worst = None
    details = {}
    for k in sorted(a):
        x, y = a[k], b[k]
        verify(
            x.shape == y.shape and x.dtype == y.dtype and np.isfinite(x).all() and np.isfinite(y).all(), "array layout"
        )
        d = abs(x.astype(float) - y.astype(float))
        if x.dtype.kind == "f":
            bad = d > (1e-8 if k == "obs" else 1e-8 + 1e-10 * abs(x))
        else:
            bad = x != y
        if k == "obs":
            zeros += int(np.count_nonzero((x[..., 0] == 0) != (y[..., 0] == 0)))
        n = int(np.count_nonzero(bad))
        if n:
            details[k] = dict(fail=n, max_abs=float(d.max()))
        values += int(x.size)
        errors += n
        if d.max() > high:
            high = float(d.max())
            worst = k
    return dict(
        values=values,
        above=errors,
        zero_mismatch=zeros,
        worst=worst,
        max_abs=high,
        fields_above=details,
        passed=not (errors or zeros),
    )


def replay(plan, pin, path, index, start):
    from . import compact_package as pkg

    task = plan["jobs"][index]
    report, digest = store.sealed(path)
    link = labels.binding(task["site"], task["arm"], plan["stations"][task["site"]], start["params"], plan["source"])
    verify(
        report["plan"] == pin
        and report["link"] == link
        and report["commit"] == plan["commit"]
        and report["site"] == task["site"]
        and report["arm"] == task["arm"],
        "task identity",
    )
    ends = [e for e in store.ENDS if e <= plan["last"]]
    verify(set(report["blocks"]) == set(map(str, ends)), "coverage")
    previous = link["inputs"]
    state = start["column"]
    for end in ends:
        row = report["blocks"][str(end)]
        meta = blocks.header(link, end, previous)
        previous, f, new, one = blocks.read_block(path / task["arm"] / str(end), meta, expected=row["report"])
        verify(blocks.check_block(f, state, new, one, start["seed"], meta) == row["checks"], "replayed closure")
        state = new
        yield end, f, pkg.flatten(dict(column=new)), pkg.flatten(dict(column=one)) if one is not None else None, digest


def audit(args):
    plan = manifest(args.plan, args.pin)
    report = dict(plan=args.pin, comparisons=[], passed=True)
    verify(0 <= args.index < len(plan["jobs"]), "index")
    site = plan["jobs"][args.index]["site"]
    start, _, _, _ = inputs.load(
        args.plan.parent / "inputs" / site, site, last=plan["last"], digest=plan["stations"][site]
    )

    def read(path):
        return replay(plan, args.pin, path / str(args.index), args.index, start)

    for a, b in zip(read(args.reference), read(args.candidate), strict=True):
        verify(a[0] == b[0] and (a[3] is None) == (b[3] is None), "year coverage")
        row = dict(end=a[0], labels=compare(a[1], b[1]), column=compare(a[2], b[2]))
        if a[3] is not None:
            row["day1"] = compare(a[3], b[3])
        row["daily_obs_abs"] = abs(a[1]["obs"] - b[1]["obs"]).max(axis=0).tolist()
        report["comparisons"].append(row)
        report["passed"] &= all(v["passed"] for v in row.values() if isinstance(v, dict))
        report.update(reference=a[4], candidate=b[4], index=args.index, site=site)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pack")
    a.add_argument("--root", type=Path, required=True)
    a.add_argument("--sites", nargs="+", required=True, choices=list(common.SITES))
    a.add_argument("--last", type=int, choices=store.ENDS, default=1965)
    a.add_argument("--arms", nargs="+", choices=list(labels.ARMS), default=["base"])
    b = sub.add_parser("preview")
    b.add_argument("--concurrency", type=int, required=True)
    b.add_argument("--minutes", type=int, required=True)
    c = sub.add_parser("run")
    c.add_argument("--cpu", type=int, required=True)
    c.add_argument("--resume", type=Path)
    d = sub.add_parser("audit")
    d.add_argument("--reference", type=Path, required=True)
    d.add_argument("--candidate", type=Path, required=True)
    for parser in (b, c, d):
        parser.add_argument("--plan", type=Path, required=True)
        parser.add_argument("--pin", required=True)
    for parser in (a, c, d):
        parser.add_argument("--output", type=Path, required=True)
    for parser in (c, d):
        parser.add_argument("--index", type=int, required=True)
    args = p.parse_args()
    if args.cmd == "pack":
        pack(args)
    elif args.cmd == "run":
        dispatch(args)
    elif args.cmd == "audit":
        audit(args)
    else:
        plan = manifest(args.plan, args.pin)
        row = array(plan, args.concurrency, args.minutes)
        tag = "hybrid-multisoil-" + plan["commit"][:8]
        row.update(cwd=str(ROOT / "transfer" / tag).replace(chr(92), "/"), submit=False)
        row["preview"] = " ".join(["sbatch", *row["options"], "multisoil_node.sh", tag, args.pin, "batch", "series01"])
        print(json.dumps(row))


if __name__ == "__main__":
    main()
