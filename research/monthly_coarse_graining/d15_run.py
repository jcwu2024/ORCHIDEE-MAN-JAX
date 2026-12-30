"""Serial D15 train/evaluate launch. One process at a time, including across recovery."""

import argparse
import os
import re
import socket
import subprocess
import time
from pathlib import Path

from . import d15_plan as plan
from .delivery_capture import verify

MODULE = "research.monthly_coarse_graining.d15_run"


def child(run, action, key):
    # sys.executable points to the underlying venv, without the cluster GLIBC loader.
    wrapper = plan.RT / "outputs/reviews/c108-359-2y/compat-jax0101-v1/python"
    return [str(wrapper), "-B", "-u", "-m", MODULE, run, action, key]


def establish(a):
    a.job = os.getenv("SLURM_JOB_ID")
    a.pilot = a.run.startswith("check-")
    name = socket.gethostname().split(".")[0]
    verify(Path.cwd().resolve() == plan.WP and plan.pool.HERE.parents[1] == plan.WP, "wrong checkout")
    if a.pilot:
        verify(
            not a.job and re.fullmatch("ibtest0[1-4]", name) and re.fullmatch("check-[0-9]{2}", a.run), "test node only"
        )
    else:
        verify(
            a.run == "train-01"
            and str(a.job).isdigit()
            and os.environ["SLURM_JOB_PARTITION"] == "cnall"
            and os.environ["SLURM_STEP_ID"].isdigit()
            and not name.startswith(("ibcln", "ibtest", "cln", "gln"))
            and all(os.environ[k] == "1" for k in ["SLURM_CPUS_PER_TASK", "SLURM_NTASKS", "SLURM_JOB_NUM_NODES"]),
            "one authorized cnall CPU only",
        )
    a.root_run = plan.OUT / a.run
    verify(a.root_run.resolve() == a.root_run and plan.OUT.resolve() == plan.OUT, "unsafe root")
    a.cpu = int(os.environ["D15_CPU"])
    verify(os.sched_getaffinity(0) == {a.cpu}, "expected one CPU")
    a.git = os.environ["ORCHIDEE_BENCH_GIT"]
    if not a.pilot:
        a.trial = os.environ["D15_TRIAL"]
        path = plan.OUT / a.trial / "ready.json"
        verify(path.resolve() == path and plan.pool.digest(path) == os.environ["D15_APPROVAL"], "preflight digest")
        a.ready = plan.jread(path)
        verify(a.ready["git"] == a.git and a.ready["contract"] == plan.CONTRACT, "preflight identity")


def worker(a):
    from . import canopy_inputs, d15_train, forge_runtime, sapling_overnight, succession_plan
    from .joint_common import fingerprint

    a.platform, a.cpus = "cpu", [a.cpu]
    a.root, a.home = succession_plan.ROOT, succession_plan.HOME
    a.index = canopy_inputs.catalogue(a.home, succession_plan.d11.SHARDS)
    plan.old.d13.history()
    plan.data.checked(plan.pool.HERE / "D15_PROTOCOL.md", plan.CONTRACT)
    plan.data.checked(plan.pool.HERE / "SAPLING_PROTOCOL.md", plan.old.PROTOCOL)
    src = (*sapling_overnight.SOURCES, "d15_train", "d15_plan", "d15_eval", "d15_run")
    _, _, catalog, info = forge_runtime.start(a, *src)
    verify(
        info["jax"] == info["jaxlib"] == "0.10.1"
        and info["version"] == "3.11.15"
        and info["optax"] == "0.2.8"
        and info["numpy"] == "2.2.6"
        and info["dataset"] == a.index["dataset"],
        "runtime",
    )
    a.identity = dict(
        seed=plan.INIT,
        architecture=plan.ARM,
        parameters=80616,
        batch=8,
        dataset=info["dataset"],
        physics=info["physics"],
        git=info["git"],
        contract=plan.CONTRACT,
        shards=succession_plan.d11.SHARDS,
        split=plan.data.plan.SPLIT_SHA,
        source=info["source"],
        norm=fingerprint(plan.pool.norm(catalog)),
        random=fingerprint(plan.old.initialize(plan.ARM, plan.INIT)),
        environment={k: info[k] for k in ("version", "jax", "jaxlib", "optax", "numpy", "backend", "x64")},
    )
    if not a.pilot:
        verify(a.identity == a.ready["identity"], "pilot and production versions differ")
    info.update(job=a.job, hostname=socket.gethostname(), check=a.pilot, proof=os.getenv("D15_APPROVAL"))
    a.reader = d15_train.reader(a.index, catalog, a.key[0])
    if a.action in ("fit", "pause"):
        d15_train.train(a, catalog, info)
    else:
        from . import d15_eval

        d15_eval.evaluate(a, catalog, info)


def checked(path):
    pin = plan.jread(path / "complete.json")["report"]
    verify(plan.pool.digest(path / "run.json") == pin, "receipt checksum")
    return plan.jread(path / "run.json"), pin


def confirm(a, key, mode):
    base = a.root_run / key / mode
    r, h = checked(base / "release")
    cfg = r["config" if mode == "fit" else "binding"]
    verify(cfg["pilot"] == a.pilot and cfg["key"] == key and cfg["identity"]["git"] == a.git, "endpoint")
    if not a.pilot:
        verify(cfg["identity"] == a.ready["identity"], "execution identity")
    if mode == "fit":
        order = plan.schedule(key, a.pilot)[1]
        verify(cfg["order"] == order and r["summary"]["seen"] == sum(map(len, order)), "coverage")
        last = base / f"batch-{len(order):03}.json"
        verify(plan.pool.digest(last) == r["last"], "last checkpoint")
        row = plan.jread(last)
        plan.data.checked(base / row["file"], row["state"])
        parent = plan.prev(key, a.pilot)
        if parent:
            prev, tok = checked(a.root_run / parent / "fit/release")
            verify(cfg["parent"] == tok and cfg["weights"] == prev["weights"], "stage weights")
            if parent[0] == key[0]:
                verify(cfg["initial"] == prev["adam"] and cfg["moments"] == prev["moments"], "stage Adam")
        else:
            verify(cfg["parent"] is None and cfg["weights"] == cfg["identity"]["random"], "initial weights")
        if not parent or parent[0] != key[0]:
            verify(cfg["initial"] == 0, "phase start")
    else:
        verify(
            cfg["endpoint"] == checked(base.parent / "fit/release")[1]
            and (set(r["sites"]) == ({plan.data.FIRST_DEV} if a.pilot else set(plan.data.plan.DEV))),
            "forecast ledger",
        )
        for k, pin in r["tables"].items():
            plan.data.checked(base / "release" / (k + ".tsv"), pin)
    return r, h


def launch(a, key, action):
    dest = a.root_run / key / action / "release"
    if not dest.exists():
        import psutil

        for _ in range(60):
            if psutil.virtual_memory().available > 14 * 2**30:
                break
            time.sleep(10)
        else:
            raise RuntimeError("insufficient available memory for a safe start")
        print("launch", key, action, time.time(), flush=True)
        subprocess.run(child(a.run, action, key), check=True)
    return confirm(a, key, action)


def trial(a):
    a.root_run.mkdir()
    signatures = {}
    for key in plan.TRIAL:
        if key == "A1":
            subprocess.run(child(a.run, "pause", key), check=True)
        r, pin = launch(a, key, "fit")
        if key == "A1":
            verify(r["runtime"]["restored"] == 1 and r["adam"] == 4, "resume did not cover both batches")
        signatures[key] = pin
        if key == "P1":
            identity = r["config"]["identity"]
        verify(identity == r["config"]["identity"] and r["updates"] > 0, "trial signature")
    ev, tok = launch(a, "A1", "eval")
    proof = dict(
        git=a.git,
        contract=plan.CONTRACT,
        identity=identity,
        stages=signatures,
        evaluation=tok,
        success=ev["success"],
        seed=plan.INIT,
    )
    print("preflight", plan.publish(a.root_run / "ready.json", proof), flush=True)


def run(a):
    from datetime import datetime, timezone

    end = int(os.environ["D15_END"])
    begin = time.time()
    verify(0 < end - begin <= 72 * 3600, "allocation")
    action = os.environ["D15_ACTION"]
    verify(
        (action == "new" and not a.root_run.exists())
        or (action == "resume" and a.root_run.is_dir() and not (a.root_run / "finished.json").exists()),
        "dispatch",
    )
    a.root_run.mkdir(exist_ok=action == "resume")
    job = dict(
        job=a.job,
        cpu=a.cpu,
        host=socket.gethostname(),
        git=a.git,
        check=os.environ["D15_APPROVAL"],
        utc=datetime.now(timezone.utc).isoformat(),
        end=end,
        action=action,
    )
    plan.publish(a.root_run / f"start-{a.job}.json", job)
    candidates, epoch_times, fits = [], [], {}
    reason = "target reached"
    for key in plan.STAGES:
        if key.startswith("A") and not (a.root_run / key).exists():
            recent = max(epoch_times[-3:] or [15000.0])
            if end - time.time() < recent * 1.12 + 1500:
                reason = f"time reserve before {key}"
                break
            if plan.deteriorating(candidates):
                reason = f"persistent deterioration before {key}"
                break
        train, pin = launch(a, key, "fit")
        fits[key] = pin
        if key[0] == "P":
            continue
        dev, token = launch(a, key, "eval")
        candidate = dict(key=key, fit=pin, eval=token, **dev["selection"])
        candidates.append(candidate)
        if key[0] == "A":
            epoch_times.append(train["summary"]["wall_s"] + dev["wall_s"])
        choice = dict(best=plan.rank(candidates), last=candidate, history=candidates)
        dest = a.root_run / key / "selection.json"
        if dest.exists():
            verify(plan.jread(dest) == choice, "recovery ranking")
        else:
            plan.publish(dest, choice)
        print("selection", key, choice["best"], candidate, flush=True)
    verify(candidates, "no valid development evaluation")
    doc = dict(job=job, fits=fits, reason=reason, elapsed=time.time() - begin, **choice)
    print("finished", reason, plan.publish(a.root_run / "finished.json", doc), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("action", nargs="?", choices=["fit", "eval", "pause"])
    p.add_argument("key", nargs="?", choices=list(plan.STAGES))
    a = p.parse_args()
    establish(a)
    if a.action:
        verify(a.key and (not a.pilot or a.key in plan.TRIAL), "stage")
        worker(a)
    elif a.pilot:
        trial(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
