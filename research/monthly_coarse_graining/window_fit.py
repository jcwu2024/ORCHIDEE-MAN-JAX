"""Full-gradient paired fits for an unchanged network, with historical replay checks."""

import argparse
import json
import os
import shutil
from functools import partial
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from . import checked_fit, shared_data, shared_fit
from . import training_catalog as catalog
from . import training_parallel as parallel
from . import training_probe as core
from . import training_replay as replay
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("WINDOW_PROTOCOL.md")
PROTOCOL = "c30201b270c739f1fc0a8549d54ea74fa742a758f3c1ce56128462cdfd485bde"
CATALOG = "785f91076007d76fe78678ecf19a6abd5626adff15b2ac3eee34387590ed298a"
BASE = Path("outputs/research/monthly_coarse_graining")
SOURCES = tuple(
    dict.fromkeys(
        checked_fit.SOURCES
        + catalog.SOURCES
        + (
            "training_replay",
            "training_parallel",
            "training_probe",
            "window_fit",
        )
    )
)
MODES = ("short", "extended")
STEPS = 730
FACTORY = "research.monthly_coarse_graining.window_fit:Source"


def lengths(mode, sites, long_sites):
    verify(mode in MODES and len(set(sites)) == len(sites), "window cohort")
    verify(len(set(long_sites)) == len(long_sites) and set(long_sites) <= set(sites), "extension cohort")
    return {s: 24 if mode == "extended" and s in long_sites else 6 for s in sites}


def checked_inputs(root, mode):
    """Rebuild the exact schedule independently of the trial's serialized history."""
    base = Path(root) / BASE
    previous = base / "scaling_round2_dbca2c43"
    inputs = catalog.index(Path(root), previous / "long_ext")
    groups, rows, evidence = inputs
    saved = previous / "catalog"
    raw = (saved / "run.json").read_bytes()
    old = json.loads(raw)
    verify(
        sha(PLAN.read_bytes()) == PROTOCOL
        and sha(raw) == CATALOG
        and replay.read(saved / "complete.json") == dict(run=CATALOG, table=sha((saved / "training.tsv").read_bytes()))
        and old["source"] == scripts(catalog.SOURCES)
        and old["groups"] == groups
        and old["inputs"] == evidence,
        "frozen protocol or training catalog changed",
    )
    roster = shared_data.roster(base / "compact_20261219/panel", "train")
    sites = [r["site"] for r in roster["rows"] if r["status"] == "admitted"]
    extra = [s for s in sites if (s, 24) in rows]
    verify(
        len(sites) == 29
        and sites == groups["core29"]
        and extra == old["extended"]
        and len(extra) == 8
        and len(old["comparisons"]) == 40
        and all(c[k]["max_abs"] == 0 for c in old["comparisons"] for k in ("initial", "forcing", "target")),
        "unmatched sites or common prefixes",
    )
    years = lengths(mode, sites, extra)
    tasks = list(shared_fit.steps(SimpleNamespace(rows=sites), 10, 17, 2))
    schedule = sha(json.dumps(tasks).encode())
    folder, digest = replay.ARCHIVES["checked"]
    baseline = base / folder
    original = replay.read(baseline / "run.json")
    start = checked_fit.start(base / replay.ARCHIVES["conditional"][0], roster, replay.CONFIG)
    verify(
        replay.file_sha(baseline / "run.json") == digest
        and replay.read(baseline / "complete.json") == dict(run=digest, updates=STEPS)
        and original["source"] == scripts(checked_fit.SOURCES)
        and original["contract"]["schedule"] == schedule
        and len(tasks) == STEPS
        and original["physics"] == replay.PHYSICS
        and original["roster"] == roster
        and original["starting"] == start
        and original["network"] == replay.CONFIG
        and original["arms"] == list(catalog.ARMS)
        and original["rate"] == core.RATE,
        "original control mismatch",
    )
    contract = dict(
        schedule=schedule,
        years=years,
        total_years=sum(years.values()) * len(catalog.ARMS) * 10,
        mode=mode,
        seed=17,
        batch=2,
        epochs=10,
        rate=core.RATE,
        source=scripts(SOURCES),
        protocol=PROTOCOL,
        catalog=CATALOG,
        original=digest,
        training=evidence,
        starting=start,
    )
    spec = dict(
        contract=contract,
        source=contract["source"],
        mode=mode,
        kind="rooted_window_joint",
        arms=original["arms"],
        starting=start,
        network=replay.CONFIG,
        parameters=core.N_PARAM,
        days=365 * max(years.values()),
        roster=roster,
        components=original["components"][:15],
        summary=original["summary"][:9],
        epochs=10,
        rate=core.RATE,
        batch=2,
        emphasis=1.0,
    )
    return spec, tasks, inputs, original


def valid_example(entry, key, years):
    verify(entry["key"] == list(key) and entry["years"] == years, "sample identity or time window")
    parts, stats = np.asarray(entry["parts"]), np.asarray(entry["stats"])
    verify(
        parts.shape == (15,)
        and stats.shape == (9,)
        and np.isfinite(parts).all()
        and np.isfinite(stats).all()
        and (parts >= 0).all()
        and 0 <= stats[7] < core.ATOL
        and np.isclose(entry["loss"], parts[:5].mean() + parts[5:].mean(), atol=1e-12, rtol=1e-12),
        "loss or carbon check",
    )
    count = stats[[4, 5, 6, 8]]
    verify(
        np.array_equal(count, np.floor(count))
        and np.all((count >= 0) & (count <= 365 * years))
        and count[1] <= count[0]
        and count[0] + max(count[2], count[3]) <= 365 * years,
        "day counts",
    )


def check_row(row, step, task, contract, old):
    epoch, keys = task
    verify(row["step"] == step and row["epoch"] == epoch and len(keys) == len(row["examples"]), "step order")
    for entry, key in zip(row["examples"], keys, strict=True):
        valid_example(entry, key, contract["years"][key[0]])
    verify(
        row["loss"] == float(np.mean([v["loss"] for v in row["examples"]]))
        and all(np.isfinite(row[k]) and row[k] >= 0 for k in ("norm", "update")),
        "batch loss or norm",
    )
    if contract["mode"] == "short":
        verify(old["step"] == step and old["epoch"] == epoch, "original step identity")
        fields = [replay.compare_arrays(old[k], row[k]) for k in ("loss", "norm", "update")]
        for a, b in zip(old["examples"], row["examples"], strict=True):
            verify(a["key"] == b["key"], "original batch order")
            fields += [
                replay.compare_arrays(a["loss"], b["loss"]),
                replay.compare_arrays(a["parts"][:15], b["parts"]),
                replay.compare_arrays(a["stats"][:9], b["stats"]),
            ]
            verify(all(a["stats"][i] == b["stats"][i] for i in (4, 5, 6, 8)), "discrete diagnostics changed")
        check = replay.summarize(fields)
        verify(check["pass_all"], f"historical step changed: {step}")
        return {k: check[k] for k in ("count", "max_abs")}


def ck_files(step):
    return (f"weights-{step:05d}.npz", f"optimizer-{step:05d}.npz")


def compare_archive(path, reference):
    """Read both NPZs, comparing integer counts exactly and floats with the registered tolerance."""
    with np.load(path, allow_pickle=False) as a, np.load(reference, allow_pickle=False) as b:
        verify(a.files == b.files and a.files, "mismatched checkpoint fields")
        check = replay.summarize([replay.compare_arrays(b[k], a[k]) for k in a.files])
    verify(check["pass_all"], "historical checkpoint values changed")
    return check


def files(root, folder, mode, step, entry, reference):
    result = []
    for name, key, digest in zip(ck_files(step), ("file", "optimizer"), ("sha", "optimizer_sha"), strict=True):
        verify(entry[key] == name and replay.file_sha(folder / name) == entry[digest], "checkpoint missing or changed")
        if mode == "short" or step == 0:
            target = Path(root) / BASE / replay.ARCHIVES["checked"][0] / name
            verify(
                reference[key] == name and replay.file_sha(target) == reference[digest], "control checkpoint changed"
            )
            if entry[digest] != reference[digest]:
                result.append(compare_archive(folder / name, target))
    return dict(identical_files=not result, numeric=replay.summarize(result)) if mode == "short" or step == 0 else None


def verify_record(root, folder, record, spec, tasks, original):
    verify(
        all(record[k] == v for k, v in spec.items())
        and record["physics"] == replay.PHYSICS
        and record["backend"] == "cpu"
        and record["precision"] == "float64",
        "training contract changed",
    )
    n = record["completed"]
    verify(len(record["history"]) == n and 0 <= n <= STEPS and str(n) in record["checkpoints"], "incomplete history")
    for i, row in enumerate(record["history"], 1):
        check = check_row(row, i, tasks[i - 1], spec["contract"], original["history"][i - 1])
        verify(row["replay"] == check, "unchecked step")
    expected = {k for k in original["checkpoints"] if int(k) <= n}
    verify(set(record["checkpoints"]) == expected, "checkpoint schedule")
    for key, entry in record["checkpoints"].items():
        check = files(root, folder, spec["mode"], int(key), entry, original["checkpoints"][key])
        verify(entry["replay"] == check, "unchecked checkpoint")


def verify_fit(root, fit):
    """Only the sealed final model is eligible for scientific assessment."""
    folder = Path(fit)
    raw = (folder / "run.json").read_bytes()
    meta = json.loads(raw)
    verify(
        meta["completed"] == STEPS
        and replay.read(folder / "complete.json") == dict(run=sha(raw), updates=STEPS)
        and not (folder / "failure.json").exists(),
        "unfinished or changed window fit",
    )
    spec, tasks, _, original = checked_inputs(root, meta["mode"])
    verify_record(root, folder, meta, spec, tasks, original)
    return meta


class Source:
    """The only runtime branch between the two arms is the requested trajectory length."""

    def __init__(self, args):
        self.cpu = args.cpu
        self.proc, self.runtime = runtime(args)
        ids = identity(args)
        verify(
            ids["physics"] == replay.PHYSICS
            and Path(ids["module"]).resolve() == Path("jax_orchidee/__init__.py").resolve()
            and all(os.environ.get(k) == v for k, v in replay.ENV.items()),
            "wrong branch, environment or module",
        )
        spec, self.tasks, inputs, self.original = checked_inputs(args.root, args.mode)
        self.dataset = catalog.TrainingWindows("core29", inputs, self.runtime, cache_size=32)
        self.record = dict(**ids, **spec, runtime=self.runtime, checkpoints={}, history=[], builds={})
        self.years = spec["contract"]["years"]
        self.objective = checked_fit.preserve_checks(partial(core.objective, block=0))

    def get(self, site, arm):
        return self.dataset.coupled(site, arm, self.years[site])


class Worker(parallel.Worker):
    def prepare_windows(self, p, norm):
        self.kernels = {}
        for _, keys in self.source.tasks:
            for key in keys:
                n = self.source.years[key[0]]
                if n not in self.kernels:
                    self.source.record["builds"][str(n)] = self.prepare(p, norm, key)
                    self.kernels[n] = self.executable
        verify(set(self.kernels) == set(self.source.years.values()), "missing compiled time window")

    def compute(self, p, norm, key):
        n = self.source.years[key[0]]
        self.executable = self.kernels[n]
        row, g = super().compute(p, norm, key)
        row.update(years=n)
        valid_example(row, key, n)
        return row, g


def require_short(root, folder):
    """Bind the extended fit to a successful zero-change replay of the first ten updates."""
    verify(folder is not None, "provide the short fit")
    meta = replay.read(folder / "run.json")
    spec, tasks, _, original = checked_inputs(root, "short")
    verify(meta["completed"] >= 10 and not (folder / "failure.json").exists(), "short control not ready")
    verify_record(root, folder, meta, spec, tasks, original)
    return dict(step=10, checkpoint=meta["checkpoints"]["10"], prefix=sha(json.dumps(meta["history"][:10]).encode()))


def initialize(args, source, init):
    from . import rooted_boundary

    r = source.record
    if not args.resume:
        p, norm, ck = rooted_boundary.load_fit(args.root / BASE / replay.ARCHIVES["conditional"][0], 1460)
        verify(ck == r["starting"], "pretrained weights changed")
        return p, norm, init(p)
    previous = args.resume
    raw = (previous / "run.json").read_bytes()
    old = json.loads(raw)
    verify(
        not (previous / "failure.json").exists()
        and not (previous / "complete.json").exists()
        and old["runtime"] == r["runtime"]
        and old["completed"] < STEPS
        and old["short_control"] == r["short_control"],
        "resume only a matching interrupted run",
    )
    spec, tasks, _, original = checked_inputs(args.root, args.mode)
    verify_record(args.root, previous, old, spec, tasks, original)
    p, norm, ck = rooted_boundary.load_fit(previous)
    verify(ck["report"] == sha(raw), "resume checkpoint changed")
    entry = old["checkpoints"][str(ck["step"])]
    moments = shared_fit.load_tree(previous / entry["optimizer"], entry["optimizer_sha"], init(p))
    for s in old["checkpoints"]:
        for f in ck_files(int(s)):
            shutil.copyfile(previous / f, args.output / f)
    r.update(
        resume=dict(step=ck["step"], run=sha(raw), folder=str(previous.resolve())),
        history=old["history"],
        checkpoints=old["checkpoints"],
        completed=old["completed"],
    )
    return p, norm, moments


def run(args):
    import jax

    from . import rooted_boundary

    worker = Worker(FACTORY, (args,))
    source = worker.source
    record = source.record
    dest = args.output
    verify((args.mode == "extended") == (args.short is not None), "supply --short only when extending")
    record["short_control"] = None if args.mode == "short" else require_short(args.root, args.short)
    dest.mkdir(exist_ok=False, parents=True)
    init, update = shared_fit.optimizer(core.RATE)
    p, norm, moments = initialize(args, source, init)
    verify(sum(a.size for a in jax.tree.leaves(p)) == core.N_PARAM, "model size")
    worker.prepare_windows(p, norm)

    def persist(i):
        verify(source.proc.cpu_affinity() == [source.cpu], "changed CPU affinity")
        if str(i) not in record["checkpoints"]:
            weights, opt = ck_files(i)
            digest = shared_fit.fit.save(dest / weights, p, norm)
            od = shared_fit.save_tree(dest / opt, moments)
            jax.tree.map(
                np.testing.assert_array_equal, (p, norm), rooted_boundary.restore(dest / weights, digest, replay.CONFIG)
            )
            jax.tree.map(np.testing.assert_array_equal, moments, shared_fit.load_tree(dest / opt, od, moments))
            entry = dict(file=weights, sha=digest, optimizer=opt, optimizer_sha=od)
            entry["replay"] = files(args.root, dest, args.mode, i, entry, source.original["checkpoints"][str(i)])
            record["checkpoints"][str(i)] = entry
        record.update(completed=i, **worker.finish())
        write(dest / "run.json", record)
        print(
            args.mode,
            i,
            round(record["cpu_s"], 2),
            round(record["wall_s"], 2),
            round(record["peak_mib"], 1),
            flush=True,
        )

    offset = len(record["history"])
    persist(offset)
    for i, task in enumerate(source.tasks[offset:], offset + 1):
        epoch, keys = task
        tick, cpu = perf_counter(), process_time()
        try:
            pair = parallel.ordered_batch(worker, None, p, norm, keys)
            p, moments, gn, dn, examples, _ = parallel.apply_batch(p, moments, pair, update)
            row = dict(
                step=i,
                epoch=epoch,
                examples=list(examples),
                loss=float(np.mean([v["loss"] for v in examples])),
                norm=gn,
                update=dn,
                cpu_s=process_time() - cpu,
                wall_s=perf_counter() - tick,
            )
            row["replay"] = check_row(row, i, task, record["contract"], source.original["history"][i - 1])
            record["history"].append(row)
            if str(i) in source.original["checkpoints"]:
                persist(i)
        except Exception as exc:
            write(
                dest / "failure.json",
                dict(
                    step=i,
                    epoch=epoch,
                    keys=keys,
                    last_saved=record["completed"],
                    reason=f"{type(exc).__name__}: {exc}",
                    **worker.finish(),
                ),
            )
            raise
    spec, tasks, _, original = checked_inputs(args.root, args.mode)
    verify_record(args.root, dest, replay.read(dest / "run.json"), spec, tasks, original)
    record.update(**worker.finish())
    write(dest / "run.json", record)
    write(dest / "complete.json", dict(run=replay.file_sha(dest / "run.json"), updates=STEPS))
    print("complete", record["mode"], record["cpu_s"], record["wall_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "output", "short", "resume"):
        parser.add_argument("--" + key, type=Path, required=key in ("root", "cache", "output"))
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    run(parser.parse_args())
