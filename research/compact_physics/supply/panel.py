"""Isolated research diagnostics only. Neither imports a release credential nor grants one."""

import argparse
import json
import os
import platform
import re
import sys
from pathlib import Path

import psutil

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import match, preflight, quota, remote, resume
from . import portable as port

ORIGIN = "286e7e39600f8276e5392dd46325dbe44fda7b3b"
PLAN = "9b78e2782f6efdb1a2751647e979a8801e5e32f65307429acf9296f40d2b2f28"
CONTROL = "0a50145c895e6209c2d6c6d2c2f8ad32eec94a45bdc4a080267d754026c2544c"
INSPECTION = "8de4d8969f48a93b4afcd19390a2075448b8044dd659055ceac0cd1a0724a317"
COMPARISON = "e257ffdd6a53ae094c933a5010c04f23983a8f32fc8d7721f2482ffe0c5988c6"
OLD = "compact-supply-" + PLAN[:12]
TRIO = remote.PILOT[1:]
SCOPE = "paired-prefix-research-v1"


def payload(folder):
    """The old input manifest is immutable. Its original code pin is distinct from the executing revision."""
    m = json.loads(port.decode(folder / "plan.json", PLAN))
    data = folder / "data"
    verify(
        folder.resolve() == folder
        and not data.is_symlink()
        and m["code"] == ORIGIN
        and m["protocol"] == port.identity("pilot")
        and set(m["sites"]) == set(remote.PILOT)
        and m["files"] == port.manifest(data),
        "unexpected prior kit",
    )
    port.decode(port.REPO / "configs/orchidee_man_250919.yaml", port.registry.CONFIG)
    return m


def legacy(parent, key, attempt, pin):
    """Read-only. No create, lock, migration, or retry in the rejected pilot."""
    folder = parent / key
    a = folder / ("attempt-" + attempt)
    verify(a.resolve() == a and not (folder / "restart.json").exists(), "review changed pilot")
    report = json.loads(port.decode(a / "run.json", pin))
    found = resume.unchanged(folder, report["identity"])
    verify(found == (a, pin, report), "not the frozen attempt")
    return a / "result", report


def gates(r, comparison):
    """Require both independent comparisons and retain the failed cross-platform gate."""
    verify(
        comparison["sample"] == CONTROL
        and comparison["windows"] == port.WINDOWS
        and comparison["original_ready"] is False
        and comparison["release"] is False
        and r["site"] == port.CONTROL
        and r["pair"]["prefix_passed"]
        and r["reader"]["probe"]["passed"]
        and r["reader"]["prefix"] == comparison["prefix"]
        and not r["windows"]["passed"]
        and r["windows"]["targets"]["beyond"] == 2
        and r["windows"]["all_labels"]["beyond"] == 8
        and comparison["cross_platform"]["beyond"] == 2
        and comparison["platform_all"]["beyond"] == 8
        and comparison["daily_full"]["passed"]
        and comparison["daily_windows"]["passed"]
        and comparison["main_29"]["passed"]
        and not comparison["active_changes"],
        "control or original refusal changed",
    )
    for key in ("direct_linux", "direct_windows"):
        row = comparison[key]
        verify(
            row["fields"] == 15
            and row["samples"] == 901550
            and not any(row[k] for k in ("beyond", "sign_changes", "zero_changes")),
            "independent supervision " + key,
        )
    try:
        remote.ready(r)
    except ValueError as exc:
        verify(str(exc) == "failed pilot", "unexpected original refusal")
    else:
        raise ValueError("review original decision")
    prefix_checks(r)
    estimate = 2 * r["total"]["wall_s"] + 180
    verify(estimate < 1200, "research time allowance")
    mib = max(4096, int(2 * r["peak_mib"]) + 1)
    return dict(wall_allowance_s=estimate, worker_mib=mib, free_mib=3 * mib + 2048)


def prefix_checks(r):
    verify(
        r["site"] in remote.PILOT
        and r["arm"] == "base"
        and r["diagnostic"] is True
        and not r["training_ready"]
        and not r["production"]
        and not r["reader"]["registered"]
        and not r["reader"]["strict_release"]
        and not r["pair"]["release"]
        and not r["pair"]["full"]
        and r["pair"]["through"] == 1962
        and r["signed"]["closed"]
        and not r["control"]["bits_different"]
        and not r["runs"]["supply"]["unchanged"]["bits_different"]
        and r["first_clock"] == 1
        and r["last_clock"] == 35040
        and r["reader"]["days"] == 730
        and r["reader"]["values"] == 901550,
        "prefix controls",
    )
    pair = r["pair"]
    if r["site"] == TRIO[-1]:
        verify(
            pair.get("reason") == "missing_independent_reference" and "prefix_passed" not in pair,
            "267 must remain unpaired",
        )
        return "missing_independent_reference"
    return "prefix_passed" if pair["prefix_passed"] else "prefix_failed"


def audit_prior(data, m, comparison, parent, env):
    _, old = legacy(parent, "checks", "960079894d3047a69b7386602df5b461", INSPECTION)
    home, r = legacy(parent, "sites/" + port.CONTROL, "52fb5b1bc53c4558b7f248219c0f8060", CONTROL)
    identity = old["identity"]
    verify(
        identity["plan"] == PLAN
        and identity["code"] == ORIGIN
        and identity["env"]["runtime"] == env["runtime"]
        and r["identity"] == dict(**identity, site=port.CONTROL, input=m["sites"][port.CONTROL], inspection=INSPECTION),
        "source identity",
    )
    resources = gates(r, comparison)
    remote.verify_prefix(home, r, port.codec(data))
    case = port.Packet(data, m, port.CONTROL)
    verify(resume.dump(match.small(home, r, case)) == resume.dump(r["pair"]), "daily and state reproduction")
    verify(resume.dump(match.platform_delta(data, home, r, case)) == resume.dump(r["windows"]), "platform reproduction")
    return resources


def context(args):
    rev = args.code
    tag = "compact-panel-" + rev[:12]
    rt = quota.RT
    tr = rt / "transfer" / tag
    wp = rt / "worktrees" / tag
    out = rt / "outputs/research" / tag
    kit = rt / "transfer" / OLD / "payload"
    prior = rt / "outputs/research" / OLD
    for p in (wp, tr, out, kit, prior):
        verify(p.resolve() == p and p.is_dir(), "wrong path")
    verify(
        sys.platform == "linux"
        and platform.machine() == "x86_64"
        and wp == port.REPO == Path.cwd()
        and psutil.Process().cpu_affinity() == [args.cpu]
        and os.environ["ORCHIDEE_OUTPUT_ROOT"] == str(out)
        and port.experiment.git("rev-parse", "HEAD") == rev
        and port.experiment.git("rev-parse", "HEAD:jax_orchidee") == port.source.PHYSICS
        and port.experiment.git("rev-parse", "HEAD:" + port.registry.BASE) == port.MOTHER
        and not port.experiment.git("status", "--porcelain", "--untracked-files=all"),
        "research checkout",
    )
    worker = args.stage == "worker"
    if worker:
        verify(
            os.environ["SLURM_JOB_ID"].isdigit()
            and not os.getenv("SLURM_ARRAY_TASK_ID")
            and os.environ["SLURM_JOB_PARTITION"] == "cnall"
            and os.environ["SLURM_NTASKS"] == "3"
            and os.environ["SLURM_CPUS_PER_TASK"] == os.environ["SLURM_JOB_NUM_NODES"] == "1"
            and os.environ["SLURM_PROCID"] in ("0", "1", "2"),
            "wrong study allocation",
        )
    else:
        verify(
            re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0]) and not os.getenv("SLURM_JOB_ID"),
            "free test host only",
        )
    port.decode(rt / "outputs/reviews/c108-359-2y/compat-jax0101-v1/python", remote.LAUNCHER)
    port.decode(Path(__file__).with_name("panel.sh"), args.script)
    quota.authenticate(*quota.receipt(out, args.quota))
    quota.capture(out, 1200 if worker else 900)
    m = payload(kit)
    env = remote.environment()
    binding = dict(
        scope=SCOPE,
        code=rev,
        script=args.script,
        plan=PLAN,
        env=env,
        prior=CONTROL,
        comparison=COMPARISON,
        inspection=INSPECTION,
        original_ready=False,
        release=False,
    )
    return kit, out, m, binding, tr, prior


def evidence(binding, proof, resources):
    return dict(
        **binding,
        check=proof,
        resources=resources,
        sites=list(TRIO),
        through=1962,
        production=False,
        training_ready=False,
        integrated_steps=0,
        cross_platform_passed=False,
        independent_15_beyond=[0, 0],
    )


def confirm(out, binding, resources, pin):
    old = resume.unchanged(out / "inspection", binding)
    verify(old is not None, "missing research inspection")
    _, proof, r = old
    verify(r["resources"] == resources and not r["production"] and not r["training_ready"], "inspection mismatch")
    expected = evidence(binding, proof, resources)
    path = out / "diagnostic.json"
    verify(not path.is_symlink() and port.decode(path, pin) == resume.dump(expected), "different evidence")
    return expected


def run(args):
    kit, out, m, binding, tr, prior = context(args)
    data = kit / "data"
    comparison = json.loads(port.decode(tr / "comparison.json", COMPARISON))
    resources = audit_prior(data, m, comparison, prior, binding["env"])
    print("retained: sample/restart refused; direct 15 beyond 0/0; platform beyond 2; no release", flush=True)
    if args.stage == "worker":
        confirm(out, binding, resources, args.evidence)
        verify(psutil.virtual_memory().available / 2**20 >= resources["free_mib"], "insufficient available memory")
        site = remote.select("worker", os.environ["SLURM_PROCID"])
        identity = dict(**binding, site=site, evidence=args.evidence, input=m["sites"][site])

        def integrate(home, r):
            remote.research(data, m, site, home, r)
            r["result"] = prefix_checks(r)
            r["release"] = False
            remote.verify_prefix(home, r, port.codec(data))
            verify(payload(kit) == m, "changed inputs")

        a, pin, r, reused = resume.transact(out / "sites" / site, identity, integrate)
        remote.verify_prefix(a / "result", r, port.codec(data))
        status = prefix_checks(r)
        verify(status == r["result"] and not r["release"], "result mismatch")
        print("reused" if reused else "sealed", site, pin, status, "release=False", flush=True)
        return
    verify(psutil.virtual_memory().available / 2**20 >= 8192, "test memory")

    def inspect(home, r):
        home.mkdir()
        cases = preflight.inspect(data, m, out)
        resume.write(home / "inspection.json", cases)
        r.update(resources=resources, integrated_steps=0, release=False)
        verify(payload(kit) == m, "changed preflight inputs")

    recheck = args.stage == "recheck"
    a, pin, r, reused = resume.transact(out / "inspection", binding, inspect, require_existing=recheck)
    cases = json.loads((a / "result/inspection.json").read_bytes())
    verify(
        set(cases) == set(remote.PILOT)
        and r["resources"] == resources
        and cases[TRIO[-1]]["blocked"]["reason"] == "missing_independent_reference"
        and all(set(cases[s]["years"]) == {"1961", "1962"} for s in TRIO[:2]),
        "research panel",
    )
    print("inspection", pin, "reused", reused, "integrated_steps", r["integrated_steps"], flush=True)
    if recheck:
        verify(reused, "recheck recomputed")
        record = evidence(binding, pin, resources)
        path = out / "diagnostic.json"
        if not path.exists():
            resume.write(path, record)
        digest = sha(resume.dump(record))
        confirm(out, binding, resources, digest)
        print("DIAGNOSTIC", digest, resources, "no publication", flush=True)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("check", "recheck", "worker"))
    p.add_argument("--cpu", type=int, required=True)
    for k in ("code", "quota", "script"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--evidence")
    args = p.parse_args(argv)
    verify((args.stage == "worker") == (args.evidence is not None), "worker evidence only")
    for k, n in (("code", 40), ("quota", 64), ("script", 64), ("evidence", 64)):
        v = getattr(args, k)
        if v is not None:
            verify(len(v) == n and re.fullmatch("[0-9a-f]+", v), "invalid " + k)
    return args


if __name__ == "__main__":
    run(arguments())
