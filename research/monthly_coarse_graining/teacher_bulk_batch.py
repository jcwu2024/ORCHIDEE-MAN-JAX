"""Bounded local D3 CPU production, one priority cohort per explicit invocation."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
from time import perf_counter

import psutil

from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_accept as accept
from . import teacher_bulk_controls as controls
from . import teacher_bulk_data as data
from . import teacher_bulk_design as design
from . import teacher_bulk_inputs as source
from . import teacher_bulk_run as production
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts

SOURCES = (*data.SOURCES, "teacher_bulk_batch")
STAGES = {
    "input": ("inputs", source.SOURCES),
    "native": ("inputs", source.SOURCES),
    "physical": ("controls", controls.SOURCES),
    "base": ("run", production.SOURCES),
    "accept": ("accept", accept.SOURCES),
    "reader": ("data", data.SOURCES),
    "extra": ("run", production.SOURCES),
    "augment": ("accept", accept.SOURCES),
    "extended": ("data", data.SOURCES),
}
FIRST = "101.0-097.0"
PHYSICAL_FAILURE = (
    "warm no-snow forcing",
    "compact heat requires warm soil",
    "new heat profile is outside warm branch",
    "unsupported daily plant transition",
)
BATCHES = tuple(bulk.inventory.PRIORITIES)
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PJRT_NPROC")


def sites(batch):
    return bulk.inventory.candidate_sites(priority=batch)


def schedule(site):
    bulk.scope(site)
    return (
        *(() if site in store.SITES else tuple(STAGES)[:6]),
        *(tuple(STAGES)[6:] if site in design.selected_sites() else ()),
    )


def status(root, site, stage):
    """Only a validated completion can skip a stage. Never retry an existing failure here."""
    paths = sorted(bulk.station(root, site).glob(stage + "-[0-9][0-9]"))
    if not paths:
        return None
    done = [p for p in paths if (p / "complete.json").is_file()]
    if done:
        verify(done == [paths[-1]], "more than one completion or attempt after success")
        r, pin = bulk.receipt(done[0], stage, site, STAGES[stage][1])
        return dict(stage=stage, status="passed", folder=done[0].name, digest=pin, cpu_s=r["cpu_s"], wall_s=r["wall_s"])
    last = paths[-1]
    failure = last / "failure.json"
    if not failure.is_file():
        return dict(stage=stage, status="interrupted", folder=last.name)
    body = failure.read_bytes()
    r = json.loads(body)
    verify(r["site"] == site and r["stage"] == stage, "failure identity")
    domain = stage in ("input", "physical", "base", "extra") and any(m in r["reason"] for m in PHYSICAL_FAILURE)
    return dict(
        stage=stage,
        status="unsupported" if domain else "failed",
        folder=last.name,
        digest=sha(body),
        reason=r["reason"],
        active=r.get("active"),
        cpu_s=r["cpu_s"],
        wall_s=r["wall_s"],
    )


def require_prior(root, batch):
    verify(FIRST in sites(BATCHES[0]) and len(schedule(FIRST)) == 9, "first case")
    for stage in schedule(FIRST):
        receipt = status(root, FIRST, stage)
        verify(receipt is not None and receipt["status"] == "passed", "first station not ready")
    for previous in BATCHES[: BATCHES.index(batch)]:
        for site in sites(previous):
            for stage in schedule(site):
                receipt = status(root, site, stage)
                verify(
                    receipt is not None and receipt["status"] in ("passed", "unsupported"), "incomplete earlier batch"
                )
                if receipt["status"] == "unsupported":
                    break


def command(args, site, stage, cpu):
    verify(stage in schedule(site), "stage outside plan")
    output = bulk.station(args.root, site) / (stage + "-01")
    verify(not output.exists(), "refuse to overwrite an attempt")
    return [
        sys.executable,
        "-B",
        "-u",
        "-m",
        f"{__package__}.teacher_bulk_{STAGES[stage][0]}",
        "--root",
        str(args.root),
        "--cache",
        str(args.cache),
        "--cpu",
        str(cpu),
        "--site",
        site,
        "--stage",
        stage,
        "--output",
        str(output),
    ]


def run(args):
    verify(
        1 <= len(args.cpus) <= 7
        and len(set(args.cpus)) == len(args.cpus)
        and set(args.cpus) <= set(psutil.Process().cpu_affinity()),
        "invalid or duplicate cores",
    )
    verify(
        all(os.environ.get(k) == "1" for k in THREADS)
        and os.environ.get("JAX_PLATFORMS") == "cpu"
        and os.environ.get("JAX_ENABLE_X64") == "1",
        "CPU single-thread plan",
    )
    verify(
        args.output.resolve().parent == (args.root / bulk.OUT).resolve()
        and args.output.name.startswith("batch-" + args.batch[:2] + "-"),
        "attempt path",
    )
    require_prior(args.root, args.batch)
    verify(shutil.disk_usage(args.root).free > 25 * 10**9, "disk margin")
    verify(psutil.virtual_memory().available > (6 + 3.3 * len(args.cpus)) * 2**30, "initial memory margin")
    args.output.mkdir(exist_ok=False)
    queue = Queue()
    # Start long jobs first within a cohort. Never reorder the scientific roster or replace an ineligible site.
    roster = sites(args.batch)
    for s in sorted(roster, key=lambda s: -len(schedule(s))):
        queue.put(s)
    t = perf_counter()
    lock = threading.Lock()
    halt = threading.Event()
    results = {}
    inputs = dict(
        contract=bulk.contract(),
        design=design.TABLE_SHA256,
        batch=args.batch,
        sites=roster,
        cpus=args.cpus,
        source=scripts(SOURCES),
        command=sys.argv,
        python=sys.executable,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    write(args.output / "inputs.json", inputs)

    def event(site, stage, cpu, action, **kwargs):
        with lock:
            row = dict(
                wall_s=perf_counter() - t,
                site=site,
                stage=stage,
                cpu=cpu,
                action=action,
                available_mib=psutil.virtual_memory().available // 2**20,
                free_mb=shutil.disk_usage(args.root).free // 10**6,
                **kwargs,
            )
            with (args.output / "events.jsonl").open("a", encoding="utf8") as stream:
                print(json.dumps(row, ensure_ascii=True), file=stream)
            print(round(row["wall_s"], 1), cpu, site, stage, action, flush=True)

    def worker(cpu):
        while not halt.is_set():
            try:
                site = queue.get_nowait()
            except Empty:
                return
            entries = {}
            try:
                for stage in schedule(site):
                    receipt = status(args.root, site, stage)
                    if receipt is None:
                        if halt.is_set():
                            return
                        if (
                            psutil.virtual_memory().available < 6 * 2**30
                            or shutil.disk_usage(args.root).free < 25 * 10**9
                        ):
                            halt.set()
                            event(site, stage, cpu, "resource_limit")
                            return
                        cmd = command(args, site, stage, cpu)
                        event(site, stage, cpu, "start", command=cmd)
                        with (args.output / f"{site}-{stage}.log").open("xb") as log:
                            task = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
                        receipt = status(args.root, site, stage)
                        verify(
                            receipt is not None and (task.returncode == 0) == (receipt["status"] == "passed"),
                            f"unrecorded process exit {task.returncode}",
                        )
                        event(site, stage, cpu, receipt["status"], result=receipt, exit=task.returncode)
                    else:
                        event(site, stage, cpu, "existing", result=receipt)
                    entries[stage] = receipt
                    if receipt["status"] != "passed":
                        if receipt["status"] != "unsupported":
                            halt.set()
                        break
                results[site] = entries
            except BaseException as exc:
                halt.set()
                event(site, "exception", cpu, "failed", reason=repr(exc))
                raise

    with ThreadPoolExecutor(max_workers=len(args.cpus)) as pool:
        tasks = [pool.submit(worker, cpu) for cpu in args.cpus]
        for task in tasks:
            task.result()
    complete = not halt.is_set() and set(results) == set(roster) and inputs["source"] == scripts(SOURCES)
    record = dict(**inputs, wall_s=perf_counter() - t, results={s: results[s] for s in roster if s in results})
    if not complete:
        write(args.output / "incomplete.json", record)
        raise RuntimeError("batch paused, inspect events before continuing")
    print("settled", args.batch, len(results), store.seal(args.output, record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cpus", nargs="+", type=int, required=True)
    parser.add_argument("--batch", choices=BATCHES, required=True)
    run(parser.parse_args())
