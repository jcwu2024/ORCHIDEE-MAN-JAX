"""Guarded preflight on Explore1000 only. This module never calls a scheduler."""

import argparse
import json
import os
import platform
import re
import sys
import tempfile
from pathlib import Path

import psutil

from research.monthly_coarse_graining import multisoil_net as net
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import phase_long
from . import match, preflight, resume, stream
from . import portable as port

RT = Path("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime")
LAUNCHER = "8bdd1c25aa519815b869671cd90749d1fe7b9907f4c675914e8e4195a12eb524"
PILOT = port.PROFILES["pilot"][1]
PACKAGES = {
    "jax": "0.10.1",
    "jaxlib": "0.10.1",
    "numpy": "2.2.6",
    "netCDF4": "1.7.2",
    "xarray": "2025.1.2",
    "PyYAML": "6.0.2",
}


def capacity(a):
    """The operator first records the live account quota. Never treat df or the D9 snapshot as that evidence."""
    keys = ("used_kib", "limit_kib", "used_entries", "limit_entries", "reserved_kib", "reserved_entries")
    verify(
        all(type(a.get(k)) is int and a[k] >= 0 for k in keys)
        and a.get("observed_utc")
        and a.get("account") == "liwei"
        and a.get("grace_active") is False
        and a.get("raw_sha256")
        and re.fullmatch("[a-f0-9]{64}", a["raw_sha256"]),
        "incomplete account review",
    )
    kib = a["limit_kib"] - a["used_kib"] - a["reserved_kib"]
    entries = a["limit_entries"] - a["used_entries"] - a["reserved_entries"]
    verify(kib >= 2 * 2**20 and entries >= 2000, "insufficient shared quota or entries")
    return dict(free_kib=kib, free_entries=entries)


def check_paths(args):
    tag = "compact-supply-" + args.pin[:12]
    tp = RT / "transfer" / tag / "payload"
    wp = RT / "worktrees" / tag
    out = RT / "outputs/research" / tag
    verify(
        sys.platform == "linux" and platform.machine() == "x86_64" and Path.cwd() == wp == port.REPO,
        "remote isolated checkout only",
    )
    for p in (tp, wp, out):
        verify(p.resolve() == p and p.is_dir(), "wrong path")
    verify(
        psutil.Process().cpu_affinity() == [args.cpu] and os.environ.get("ORCHIDEE_OUTPUT_ROOT") == str(out),
        "wrong CPU or output root",
    )
    if args.stage == "worker":
        verify(
            os.environ["SLURM_JOB_ID"].isdigit()
            and os.environ["SLURM_JOB_PARTITION"] == "cnall"
            and os.environ["SLURM_NTASKS"] == "3"
            and os.environ["SLURM_CPUS_PER_TASK"] == "1"
            and os.environ["SLURM_JOB_NUM_NODES"] == "1"
            and os.environ.get("SLURM_PROCID") in {"0", "1", "2"},
            "wrong allocation",
        )
    else:
        verify(
            re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0]) and not os.getenv("SLURM_JOB_ID"),
            "only a free CPU test node",
        )
    launcher = RT / "outputs/reviews/c108-359-2y/compat-jax0101-v1/python"
    port.decode(launcher, LAUNCHER)
    port.decode(Path(__file__).with_name("pilot.sh"), args.script)
    cap = json.loads(port.decode(out / ("capacity-" + args.quota + ".json"), args.quota))
    capacity(cap)
    port.decode(out / ("quota-" + cap["raw_sha256"] + ".txt"), cap["raw_sha256"])
    disk = os.statvfs(out)
    verify(
        disk.f_bavail * disk.f_frsize >= 2 * 2**30 and (not disk.f_files or disk.f_favail >= 2000), "filesystem space"
    )
    with tempfile.TemporaryDirectory(dir=out, prefix="scratch-") as tmp:
        resume.write(Path(tmp) / "probe.json", dict(writable=True))
    return tp, out


def environment():
    import optax

    import jax_orchidee
    from jax_orchidee.runners.run_identity import runtime_identity

    r = runtime_identity()
    verify(
        Path(jax_orchidee.__file__).resolve().parents[1] == port.REPO
        and r["source_sha256"] == store.PACKAGE
        and r["platform"] == ["Linux", "x86_64"]
        and r["python"] == "3.11.15"
        and r["packages"] == PACKAGES
        and r["backend"] == "cpu"
        and r["x64"]
        and not r["disable_jit"]
        and r["matmul_precision"] is None
        and not r["xla_flags"]
        and optax.__version__ == "0.2.8",
        "incompatible runtime",
    )
    return dict(
        runtime=r,
        psutil=psutil.__version__,
        optax=optax.__version__,
        launcher=LAUNCHER,
        python=sys.executable,
        module=jax_orchidee.__file__,
    )


def ready(r):
    """A preflight is a control and a scheduling estimate, never a teacher release."""
    verify(
        r["site"] == port.CONTROL
        and r["pair"]["prefix_passed"]
        and r["windows"]["passed"]
        and r["reader"]["probe"]["passed"]
        and not r["control"]["bits_different"]
        and not r["runs"]["supply"]["unchanged"]["bits_different"]
        and r["reader"]["values"] == 901550
        and r["last_clock"] == 35040
        and not r["training_ready"],
        "failed pilot",
    )
    # Measured three-pass elapsed, plus conservative slow-down, start and final readback.
    estimate = 2 * r["total"]["wall_s"] + 180
    verify(estimate < 1200, "review wall time before submitting")
    mib = max(4096, int(2 * r["peak_mib"]) + 1)
    return dict(wall_allowance_s=estimate, worker_mib=mib, free_mib=3 * mib + 2048)


def verify_prefix(home, r, code):
    ex = code["unpack"](home / "prefix.npz", r["reader"]["prefix"]["pin"])
    for k, fp in r["reader"]["prefix"]["fingerprints"].items():
        verify(code["fingerprint"](net.item(ex, k)) == fp, "changed training tensor")
    for key in ("plain", "labels", "supply"):
        base = home / key
        row = r["runs"][key]
        for y in (1961, 1962):
            phase_long.restore(phase_long.read(base, row, str(y)), (y - 1960) * 17520)
    verify(stream.compare(home, r["runs"], 2) == r["control"], "restart controls")


def select(stage, rank=None):
    if stage == "worker":
        verify(rank in ("0", "1", "2"), "worker number")
        return PILOT[1 + int(rank)]
    verify(stage in ("sample", "restart"), "unknown stage")
    return port.CONTROL


def research(data, m, site, home, r):
    import resource

    started = stream.timer()
    r.update(
        site=site,
        host=platform.node(),
        job=os.environ.get("SLURM_JOB_ID"),
        command=sys.argv,
        affinity=psutil.Process().cpu_affinity(),
        load_average=list(os.getloadavg()),
    )
    case = port.Packet(data, m, site)
    days, met = case.met()
    r.update(
        load=store.elapsed(started),
        source=case.identity,
        pins=case.pins,
        met=met,
        controls=case.controls,
        flags=case.flags,
        material=case.material,
        params=case.weather["paper"]["parameter_readback"],
        arjv=case.weather["paper"]["arjv"],
    )
    t = stream.timer()
    r["phase"] = "physical"
    stream.produce(home, r, case, days)
    r["physical"] = store.elapsed(t)
    t = stream.timer()
    r["phase"] = "readback"
    r["reader"] = match.readback(data, home, r, case, days)
    r["readback"] = store.elapsed(t)
    t = stream.timer()
    r["phase"] = "comparison"
    r["pair"] = match.pair(home, r, case)
    if site == port.CONTROL:
        r["windows"] = match.platform_delta(data, home, r, case)
    r.update(
        pair_time=store.elapsed(t),
        total=store.elapsed(started),
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    r["phase"] = "checked"
    print("research only", site, r["pair"].get("prefix_passed", r["pair"].get("reason")), flush=True)


def run(args):
    kit, out = check_paths(args)
    m = port.check_kit(kit, args.pin)
    verify(m["protocol"] == port.identity("pilot") and args.code == m["code"], "pilot only")
    data = kit / "data"
    env = environment()
    binding = dict(plan=args.pin, code=args.code, script=args.script, env=env)
    check = out / "checks"

    def inspect(home, r):
        home.mkdir()
        resume.write(home / "inspection.json", preflight.inspect(data, m, out))

    if args.stage == "check":
        _, proof, _, _ = resume.transact(check, binding, inspect)
        print("inspection", proof, flush=True)
        return
    # Three ranks can start simultaneously. They only read an already sealed inspection.
    existing = resume.unchanged(check, binding)
    verify(existing is not None, "missing inspection")
    _, proof, _ = existing
    print("inspection", proof, flush=True)

    def bind(s):
        return dict(**binding, site=s, inspection=proof, input=m["sites"][s])

    site = select(args.stage, os.getenv("SLURM_PROCID"))
    folder = out / "sites" / site
    minimum = 8192
    if args.stage == "worker":
        control = out / "sites" / port.CONTROL
        previous = resume.unchanged(control, bind(port.CONTROL))
        verify(previous is not None, "missing control")
        _, prior, first = previous
        resources = ready(first)
        receipt = dict(**binding, control=prior, inspection=proof, resources=resources)
        verify(
            sha(resume.dump(receipt)) == args.ready and (control / "restart.json").read_bytes() == resume.dump(receipt),
            "preflight restart not verified",
        )
        minimum = resources["free_mib"]
    verify(psutil.virtual_memory().available / 2**20 >= minimum, "insufficient free memory")

    def action(home, r):
        research(data, m, site, home, r)
        verify(port.check_kit(kit, args.pin) == m, "input changed during integration")

    path, pin, r, skipped = resume.transact(folder, bind(site), action, require_existing=args.stage == "restart")
    print("reused" if skipped else "sealed", site, pin, flush=True)
    if args.stage == "restart":
        verify(skipped, "did not skip control")
        verify_prefix(path / "result", r, port.codec(data))
        _, same, _ = resume.unchanged(folder, bind(site))
        verify(same == pin, "changed control on re-entry")
        receipt = dict(**binding, control=pin, inspection=proof, resources=ready(r))
        marker = folder / "restart.json"
        if not marker.exists():
            resume.write(marker, receipt)
        verify(marker.read_bytes() == resume.dump(receipt), "changed restart proof")
        print("RESTART", sha(resume.dump(receipt)), receipt["resources"], flush=True)
    elif args.stage == "sample":
        print("pilot", ready(r), flush=True)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("check", "sample", "restart", "worker"))
    p.add_argument("--cpu", type=int, required=True)
    for name in ("pin", "script", "quota", "code"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--ready")
    args = p.parse_args(argv)
    for k in ("pin", "script", "quota", "code", "ready"):
        v = getattr(args, k)
        if k == "ready" and args.stage != "worker":
            verify(v is None, "unexpected restart hash")
        else:
            verify(re.fullmatch("[0-9a-f]{40}" if k == "code" else "[0-9a-f]{64}", v or ""), "invalid " + k)
    return args


if __name__ == "__main__":
    run(arguments())
