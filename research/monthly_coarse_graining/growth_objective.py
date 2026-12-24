"""Compare visit losses to fixed-weight carbon losses on the same nominal training windows.

Read only the published daily predictions, targets and optimization histories.
The signed entrance is the one used for the autonomous training loss. No forecast
or parameter update is made here. Hydrology loss components are not recoverable
from these daily archives and are never silently set to zero.
"""

import argparse
import calendar
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import growth_readback as read
from . import growth_training as training

TERMS = ("daily_flux", "monthly_flux", "annual_flux", "stock", "end_stock")


def direct(x, y):
    """Reproduce the five components in NumPy independently of the compiled reduction."""
    read.require(x.shape == y.shape and x.shape in ((6*365, 6), (35*365, 6)), "training window")
    read.require(np.isfinite(x).all() and np.isfinite(y).all(), "daily carbon")

    def huber(v):
        a = np.abs(v)
        return np.where(a < 1, .5 * v**2, a - .5).mean()

    cols = [0, 1, 4, 5]
    rms = np.sqrt((y[:, cols]**2).mean(axis=0))
    z = (x - y)[:, cols] / np.maximum(rms, [.25, .20, .10, .05])
    yearly = z.reshape(-1, 365, 4)
    lengths = [calendar.monthrange(2001, m)[1] for m in range(1, 13)]
    chunks = np.split(yearly, np.cumsum(lengths[:-1]), axis=1)
    monthly = np.stack([a.mean(1) for a in chunks], 1)
    stock = (x-y)[:, 2:4] / np.maximum(.05 * np.abs(y[:, 2:4]), .25)
    return np.array([huber(z), huber(monthly/.35), huber(yearly.mean(1)/.15), huber(stock), huber(stock[364::365])])


def visits(history):
    arms = defaultdict(lambda: defaultdict(list))
    for row in history:
        _, site, key = row["key"]
        arms[site][key].append(np.mean(row["terms"][:5]))
    result = {}
    for data in training.balance(history):
        site = data["site"]
        base = np.mean(arms[site]["base"])
        other = [np.mean(v) for k, v in arms[site].items() if k != "base"]
        read.close(np.mean([base, *other]), data["carbon"], "visit weighting")
        result[site] = dict(visit_base=base, visit_alternatives=np.mean(other), visit_all=data["carbon"])
    return result


def archive(path, digest, stop):
    read.require(read.digest(path) == digest, "archived day outputs")
    with np.load(path, allow_pickle=False) as f:
        y = f["obs"]
    read.require(y.shape == (18250, 6), "incomplete forecast")
    return y[:stop]


def extract(root, report, model, kernel, loss_key):
    folder, state = read.stage(root, report, model, False)
    read.require(state["source"]["daily_joint"] == loss_key, "different carbon loss implementation")
    weights = report["endpoints"][model]
    read.require(state["fit"] == weights and len(state["roster"]) == 78, "trained cohort")
    history = root / read.BASE / model / "joint-01"
    if model.endswith("-18"):
        history, = [p for p in (root / read.D4 / model[:-3]).glob("fit-??") if (p / "complete.json").exists()]
    during = visits(training.logs(history, weights["report"]))
    rows = []
    for s, stamp in state["sites"].items():
        dest = folder / s
        entry = read.receipt(dest, stamp)
        years = state["roster"][s]["last"] - 1960
        row = dict(model=model, site=s, years=years, **during[s])
        signed = entry["modes"]["signed"]
        row["status"] = signed["calls"]["full"]["status"]
        if row["status"] == "ok":
            x = archive(dest / "signed.npz", signed["checksum"], years * 365)
            y = archive(dest / "physical.npz", entry["physical"], years * 365)
            actual = np.asarray(kernel(x, y))
            independent = direct(x, y)
            read.close(actual, independent, "nominal carbon loss")
            stock_mae = np.abs((x-y)[364::365, 2:4]).mean(0)
            row.update(zip(TERMS, actual, strict=True))
            row.update(fixed=actual.mean(), numpy_difference=np.max(np.abs(actual-independent)),
                       mae_AGB=stock_mae[0], mae_BGB=stock_mae[1])
        rows.append(row)
    return rows


def main(args):
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    import jax

    from . import daily_joint

    read.require(jax.config.x64_enabled and jax.default_backend() == "cpu", "CPU x64 required")
    report = read.receipt(args.review, args.pin)
    kernel = jax.jit(daily_joint.carbon_terms)
    pin = read.digest(Path(daily_joint.__file__))
    rows = [r for model in report["training_evaluations"] for r in extract(args.root, report, model, kernel, pin)]
    args.output.mkdir(parents=True, exist_ok=False)
    fields = training.write(args.output / "carbon.tsv", rows)
    record = dict(cmd=sys.orig_argv, review=args.pin, script=read.digest(Path(__file__)),
                  reader=read.digest(Path(read.__file__)), logs=read.digest(Path(training.__file__)),
                  carbon_loss=pin, jax=jax.__version__, numpy=np.__version__, fields=fields)
    path = args.output / "run.json"
    path.write_bytes((json.dumps(record, indent=2, allow_nan=False) + "\n").encode())
    print(read.digest(path), fields)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "review", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--pin", required=True)
    p.add_argument("--cpu", required=True, type=int)
    main(p.parse_args())
