"""Lane-by-lane readback, including Adam, the unaveraged gradient, the physical carry and diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import forge_pool as pool
from . import sapling_plan as plan
from .delivery_capture import verify


def read(path):
    pin = json.loads((path / "complete.json").read_bytes())["report"]
    verify(pool.digest(path / "run.json") == pin and not (path / "failure.json").exists(), "incomplete result")
    row = json.loads((path / "run.json").read_bytes())
    verify(
        row["runtime"]["protocol"] == plan.PROTOCOL
        and row["runtime"]["physics"] == pool.PHYSICS
        and row["runtime"]["shards"] == plan.d13.prior.d11.SHARDS,
        "scientific source",
    )
    return row, pin


def vectors(path, row, seed, key="vectors"):
    (rec,) = [r for r in row["vectors"][key] if r["seed"] == seed]
    f = path / rec["file"]
    verify(f.parent == path and pool.digest(f) == rec["sha256"] and f.stat().st_size == rec["bytes"], "replay vector")
    with np.load(f, allow_pickle=False) as z:
        return dict(z)


def diff(x, y):
    verify(x.keys() == y.keys() and x, "field mismatch")
    stats = {}
    for k, a in x.items():
        b = y[k]
        verify(
            a.dtype == b.dtype and a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
            "shape or dtype " + k,
        )
        s = stats.setdefault(k.split("_")[0], dict(max_abs=0.0, energy=0.0, error=0.0, integers=True, elements=0))
        s["elements"] += a.size
        if a.dtype.kind in "biu":
            s["integers"] &= np.array_equal(a, b)
        else:
            d = a - b
            s["max_abs"] = max(s["max_abs"], float(np.max(np.abs(d), initial=0.0)))
            s["energy"] += float(np.sum(a * a))
            s["error"] += float(np.sum(d * d))
    for s in stats.values():
        energy = s.pop("energy")
        error = s.pop("error")
        s["rel_l2"] = float(np.sqrt(error / energy)) if energy else (None if error else 0.0)
    return stats


def compare(root, left, right, seed):
    a, pin = read(root / left)
    b, other = read(root / right)

    def binding(r):
        c = r["config"]
        i = c["seeds"].index(seed)
        return (
            r["dataset"],
            r["batch_pin"],
            r["batch"]["sites"],
            r["batch"]["shards"],
            r["parents"][i],
            r["initial"][i],
            r["rate"],
            r["parameters"],
            *(c[k] for k in ("task", "sites", "years", "arm", "phase", "growth", "origin", "strict")),
        )

    verify(binding(a) == binding(b), "different source, weights, optimizer, schedule or arguments")
    for r in (a, b):
        verify(
            len(r["raw"]) == r["config"]["repeat"] + 1
            and all(all(q["success"]) for q in r["raw"])
            and all(u["pass_1e8"] for u in r["repeats"]),
            "unusable measurement",
        )
    d = diff(vectors(root / left, a, seed), vectors(root / right, b, seed))
    peak = max(s["max_abs"] for s in d.values())
    discrete = all(s["integers"] for s in d.values())
    return dict(
        left=left,
        right=right,
        seed=seed,
        left_pin=pin,
        right_pin=other,
        passed=discrete and peak <= 1e-8,
        max_abs=peak,
        discrete=discrete,
        by_group=d,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("pairs", nargs="+")
    cli = ap.parse_args()
    for pair in cli.pairs:
        left, right, s = pair.split(":")
        q = compare(cli.root, left, right, int(s))
        print(pair, q["passed"], q["max_abs"], {k: v["rel_l2"] for k, v in q["by_group"].items()})
