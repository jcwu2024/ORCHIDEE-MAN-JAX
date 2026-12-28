"""Finite eight-site, cold-start research comparison on Explore1000. Never submits a job."""

import argparse
import json
import os
import platform
import re
from pathlib import Path

import psutil

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import paired_validation as pv
from . import panel, portable, quota, remote, resume, study_checks, surface_probe

SCOPE = "eight-base-cold-v1"
SITES = portable.protocol.EIGHT
MIN_MIB = 4 * 8192 + 2048


def select(rank, slot):
    verify(rank in ("0", "1", "2", "3") and slot in ("0", "1"), "unapproved station slot")
    return SITES[int(rank) + 4 * int(slot)]


def paths(args):
    tag = "compact-paired-" + args.pin[:12]
    rt = quota.RT
    kit = rt / "transfer" / tag / "payload"
    wp = rt / "worktrees" / tag
    out = rt / "outputs/research" / tag
    for path in (kit, wp, out):
        verify(path.resolve() == path and path.is_dir(), "paired directory")
    verify(
        Path.cwd() == wp == portable.REPO
        and platform.system() == "Linux"
        and psutil.Process().cpu_affinity() == [args.cpu]
        and os.environ["ORCHIDEE_OUTPUT_ROOT"] == str(out)
        and os.environ["ORCHIDEE_DATA_ROOT"] == str(kit / "data"),
        "dedicated paired context",
    )
    worker = args.stage == "worker"
    if worker:
        verify(
            os.environ["SLURM_JOB_ID"].isdigit()
            and not os.getenv("SLURM_ARRAY_TASK_ID")
            and os.environ["SLURM_JOB_PARTITION"] == "cnall"
            and os.environ["SLURM_NTASKS"] == "4"
            and os.environ["SLURM_CPUS_PER_TASK"] == os.environ["SLURM_JOB_NUM_NODES"] == "1",
            "allocation",
        )
        select(os.environ["SLURM_PROCID"], args.slot)
    else:
        verify(
            re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0]) and not os.getenv("SLURM_JOB_ID"),
            "free test node only",
        )
    portable.decode(rt / "outputs/reviews/c108-359-2y/compat-jax0101-v1/python", remote.LAUNCHER)
    portable.decode(Path(__file__).with_name("paired.sh"), args.script)
    report, raw = quota.receipt(out, args.quota)
    quota.authenticate(report, raw)
    verify(report["prepare"] and report["version"] == 3, "not the eight-site reservation")
    quota.capture(out, 7200 if worker else 900, paired=True)
    verify(psutil.virtual_memory().available / 2**20 >= (MIN_MIB if worker else 8192), "available memory")
    return kit, out


def site_inputs(kit, pin, code, site):
    """Verify the selected station and shared readers before and after integrating; avoid 8 full-kit scans."""
    m = json.loads(portable.decode(kit / "plan.json", pin))
    verify(
        m["protocol"] == portable.identity("paired")
        and m["code"] == code
        and set(m["sites"]) == set(SITES)
        and site in SITES,
        "plan or scope",
    )
    data = kit / "data"
    path = data / site
    verify(path.resolve() == path and path.is_dir(), "site directory")
    wanted = {k.split("/", 1)[1]: v for k, v in m["files"].items() if k.startswith(site + "/")}
    verify(wanted and portable.manifest(path) == wanted, "changed site data")
    for k, (size, digest) in m["files"].items():
        if "/" not in k:
            verify(not (data / k).is_symlink() and len(portable.decode(data / k, digest)) == size, "shared asset")
    portable.decode(portable.REPO / "configs/orchidee_man_250919.yaml", portable.registry.CONFIG)
    portable.codec(data)
    return m


def controls(args, env):
    return dict(
        scope=SCOPE,
        plan=args.pin,
        code=args.code,
        script=args.script,
        env=env,
        quota=args.quota,
        prior=study_checks.EVIDENCE,
        prior_reports=study_checks.REPORTS,
        original_ready=False,
        production=False,
        training_ready=False,
        release=False,
    )


def proof(out, binding):
    finished = resume.unchanged(out / "checks", binding)
    verify(finished is not None, "missing eight-site preflight")
    a, pin, r = finished
    result = json.loads((a / "result/inspection.json").read_bytes())
    verify(
        set(result) == set(SITES)
        and r["integrated_steps"] == 0
        and not r["production"]
        and not r["training_ready"]
        and all(
            row["reference"]["checkpoints"] == 101 and row["reference"]["days"] == 18250 for row in result.values()
        ),
        "missing full references",
    )
    return dict(**binding, inspection=pin, sites=list(SITES), first=1, last=876000, minimum_mib=MIN_MIB)


def inspect(args, out, kit, binding):
    m = portable.check_kit(kit, args.pin)
    verify(m["protocol"] == portable.identity("paired") and m["code"] == args.code, "paired only")
    rt = quota.RT
    old = rt / "transfer" / panel.OLD / "payload"
    trio = rt / "outputs/research" / ("compact-panel-" + study_checks.CODE[:12])
    if args.stage == "surface":

        def trace(home, r):
            home.mkdir()
            r["diagnostic"] = surface_probe.compare(old, home)
            print("14 recorded inputs", r["diagnostic"]["pin"], flush=True)

        _, pin, _, skip = resume.transact(out / "surface", dict(**binding, trace=surface_probe.TRACE), trace)
        print("surface", pin, "reused", skip, flush=True)
        return

    def check(home, r):
        home.mkdir()
        r.update(integrated_steps=0, release=False)
        previous = study_checks.inspect(trio, old, reread=True)
        resume.write(home / "trio.json", previous)
        stations = {}
        for site in SITES:
            verify(site_inputs(kit, args.pin, args.code, site) == m, "worker identity")
            stations[site] = pv.inspect(kit / "data", m, site)
            print("annual controls", site, stations[site]["reference"]["legacy"]["passed"], flush=True)
        resume.write(home / "inspection.json", stations)
        verify(portable.check_kit(kit, args.pin) == m, "changed during readback")

    recheck = args.stage == "recheck"
    _, pin, _, skip = resume.transact(out / "checks", binding, check, require_existing=recheck)
    print("preflight", pin, "reused", skip, "new integration steps 0", flush=True)
    if recheck:
        verify(skip, "unexpected computation")
        evidence = proof(out, binding)
        target = out / "study.json"
        if not target.exists():
            resume.write(target, evidence)
        verify(not target.is_symlink() and target.read_bytes() == resume.dump(evidence), "changed study receipt")
        print("STUDY", sha(resume.dump(evidence)), "release=False", flush=True)


def run(args):
    kit, out = paths(args)
    binding = controls(args, remote.environment())
    if args.stage != "worker":
        return inspect(args, out, kit, binding)
    p = out / "study.json"
    verify(
        not p.is_symlink() and portable.decode(p, args.evidence) == resume.dump(proof(out, binding)),
        "invalid research proof",
    )
    site = select(os.environ["SLURM_PROCID"], args.slot)
    m = site_inputs(kit, args.pin, args.code, site)
    identity = dict(**binding, site=site, input=m["sites"][site], study=args.evidence)

    def execute(home, r):
        pv.integrate(kit / "data", m, site, home, r)
        verify(site_inputs(kit, args.pin, args.code, site) == m, "changed during integration")

    a, pin, r, reused = resume.transact(out / "sites" / site, identity, execute)
    if reused:
        pv.review(a / "result", r, kit / "data")
    print("reused" if reused else "sealed", site, pin, r["outcome"], "release=False", flush=True)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("check", "recheck", "surface", "worker"))
    p.add_argument("--cpu", type=int, required=True)
    for key in ("code", "quota", "pin", "script"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--slot", choices=("0", "1"))
    p.add_argument("--evidence")
    a = p.parse_args(argv)
    for key in ("slot", "evidence"):
        verify((a.stage == "worker") == (getattr(a, key) is not None), "worker parameters only")
    for key in ("code", "quota", "pin", "script", "evidence"):
        v = getattr(a, key)
        if v is not None:
            verify(len(v) == (40 if key == "code" else 64) and re.fullmatch("[0-9a-f]+", v), "invalid " + key)
    return a


if __name__ == "__main__":
    run(arguments())
