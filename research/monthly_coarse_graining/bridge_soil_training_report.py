"""Read back the four B8a training histories, including paired starts, pilots and CPU cost."""

import argparse
from math import fsum, isfinite
from pathlib import Path
from time import perf_counter, process_time


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    return cli.parse_args()


if __name__ == "__main__":
    import psutil

    opts = options()
    psutil.Process().cpu_affinity([opts.cpu])

# ruff: noqa: E402
import numpy as np

from . import bridge_report
from . import bridge_soil_fit as fit
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = fit.SOURCES + ("bridge_report", "bridge_soil_training_report")
PILOTS = (("carry", 43), ("masked", 71))


def paired(left, right):
    """Separate the intended input difference from order, optimizer or data changes."""
    verify((left["mode"], right["mode"]) == fit.day.MODES, "pair order")
    for field in (
        "seed",
        "initial",
        "batch",
        "parameters",
        "learning_rate",
        "sites",
        "arms",
        "archive",
        "source",
        "protocol",
        "runtime",
        "completed",
        "fields",
    ):
        verify(left[field] == right[field], ("different paired configuration", field))
    for a, b in zip(left["epochs"], right["epochs"], strict=True):
        verify(all(a[k] == b[k] for k in ("epoch", "order", "steps", "exposures")), "different training order")
        verify(a["checkpoint"]["weights"] != b["checkpoint"]["weights"], "identical treatment weights")


def gradient_check(c):
    ad, fd = np.asarray(c["gradient"]), np.asarray(c["finite_difference"])
    verify(ad.shape == fd.shape == (2,) and np.isfinite([ad, fd]).all(), "invalid derivative check")
    verify(c["root_support"] and c["masked_invariant"] and (abs(fd) > 1e-10).all(), "inactive probe")
    verify(np.max(abs(ad - fd)) == c["max_error"], "wrong probe error")
    np.testing.assert_allclose(ad, fd, rtol=1e-4, atol=1e-7)


def pilot_check(p, r):
    verify(p["pilot"] and p["completed"] == 0 and not p["epochs"], "pilot performed formal updates")
    for key in (
        "mode",
        "seed",
        "initial",
        "source",
        "archive",
        "protocol",
        "physics",
        "runtime",
        "parameters",
        "learning_rate",
        "sites",
        "arms",
        "batch",
        "fields",
        "control",
    ):
        verify(p[key] == r[key], ("pilot changed", key))
    for key in ("state", "history"):
        verify(p["warm"][key] == r["warm"][key], ("changed warmup", key))


def costs(r, digest):
    gradient_check(r["control"])
    epochs = r["epochs"]
    n = len(epochs) * fit.N
    c = fsum(e["cpu_s"] for e in epochs)
    u = fsum(e["step_wall_s"] for e in epochs)
    t = fsum(e["extract_wall_s"] for e in epochs)
    a = fsum(e["wall_s"] for e in epochs)
    verify(0 <= c <= r["cpu_s"] and 0 <= u + t <= a <= r["wall_s"], "overlapping costs")
    verify(all(isfinite(r[k]) and r[k] > 0 for k in ("cpu_s", "wall_s", "peak_mib", "private_mib")), "fit costs")
    verify(len(r["warm"]["repeats"]) == 3, "same-input repetitions")
    return dict(
        mode=r["mode"],
        seed=r["seed"],
        purpose="pilot" if r["pilot"] else "fit",
        cpu=r["cpu"],
        steps=r["completed"],
        days=n,
        clipped=sum(e["stats"]["clipped"] for e in epochs),
        cpu_s=r["cpu_s"],
        wall_s=r["wall_s"],
        epochs_cpu_s=c,
        epochs_wall_s=a,
        steps_wall_s=u,
        extraction_wall_s=t,
        days_per_epoch_cpu_s=n / c if n else None,
        compile_cpu_s=r["compile"]["cpu_s"],
        control_cpu_s=r["test"]["cpu_s"],
        peak_mib=r["peak_mib"],
        final_private_mib=r["private_mib"],
        max_ad_fd=r["control"]["max_error"],
        initial=r["initial"],
        final=epochs[-1]["checkpoint"]["weights"] if epochs else None,
        receipt=digest,
    )


def check_epochs(folder, r):
    template = fit.state0(r["seed"])
    block = np.asarray(template[0]["context"][0][31:42])
    rows = []
    for e in r["epochs"]:
        cp = e["checkpoint"]
        state = fit.load_tree(folder / cp["file"], cp["sha"], template)
        p, opt = state
        verify(
            int(opt[1][0].count) == e["epoch"] * fit.STEPS
            and fit.fingerprint(state) == cp["state"]
            and fit.fingerprint(p) == cp["weights"],
            "intermediate state",
        )
        # The last eleven pre-weather inputs are the masked or actual z values.
        change = float(np.max(abs(p["context"][0][31:42] - block)))
        verify((change > 0) == (r["mode"] == "carry"), "hidden water input changed unexpectedly")
        rows.append(
            dict(
                mode=r["mode"],
                seed=r["seed"],
                epoch=e["epoch"],
                exposures=e["exposures"],
                updates=e["steps"],
                **e["stats"],
                water_input_change=change,
                cpu_s=e["cpu_s"],
                wall_s=e["wall_s"],
                order=e["order"],
                weights=cp["weights"],
            )
        )
    return rows


def run(args):
    c, t = process_time(), perf_counter()
    proc, ident = runtime(args)
    ids = identity(args)
    fit.archive.trace.batch_parents.check_runtime(args, ids)
    folder = args.root / fit.archive.BASE
    source = scripts(SOURCES)
    ar, reference = fit.archive.sealed(folder / "archive")
    verify(ar["runtime"] == ident, "environment differs from archive")
    for value in fit.archive.arrays(folder / "archive", ar).values():
        fit.archive.close_mapping(value)
    runs, epochs, starts = [], [], []
    for seed in fit.day.SEEDS:
        records = []
        for mode in fit.day.MODES:
            path = folder / "fit" / mode / str(seed)
            r, digest = fit.sealed(path, mode, seed)
            verify(
                r["archive"] == reference and all(r[k] == ar[k] for k in ("sites", "arms", "runtime")),
                "different archive",
            )
            records.append(r)
            if (mode, seed) in PILOTS:
                test = folder / "pilot" / mode / str(seed)
                rec = read_json(test / "complete.json")
                verify(rec["steps"] == 0 and not (test / "failure.json").exists(), "unverified pilot")
                p = read_json(test / "run.json", rec["run"])
                pilot_check(p, r)
                runs.append(costs(p, rec["run"]))
            runs.append(costs(r, digest))
            epochs.extend(check_epochs(path, r))
        paired(*records)
        starts.append(records[0]["initial"])
    verify(len(set(starts)) == 2 and len(epochs) == 48 and len(runs) == 6, "replication")
    verify(source == scripts(SOURCES) and fit.archive.sealed(folder / "archive")[1] == reference, "changed sources")
    args.output.mkdir(parents=True, exist_ok=False)
    files = {
        name: bridge_report.save(args.output / f"BRIDGE_SOIL_TRAIN_{name.upper()}.tsv", rows)
        for name, rows in (("runs", runs), ("epochs", epochs))
    }
    record = dict(
        **ids,
        runtime=ident,
        protocol=fit.day.PROTOCOL,
        source=source,
        archive=reference,
        files=files,
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print(record["files"], record["cpu_s"], record["wall_s"], record["peak_mib"])


if __name__ == "__main__":
    run(opts)
