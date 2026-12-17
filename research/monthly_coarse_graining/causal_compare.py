"""Discrete synthetic inversion and step-size diagnostics at the common day-one restart."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from .audit_v6 import write_csv
from .causal_teacher import STEPS
from .delivery_capture import sha, verify

GRID = (-0.1, -0.01, 0.0, 0.01, 0.1)


def read(path):
    with path.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def vector(rows):
    """Three months by two fluxes, starting on January 2."""
    verify([int(r["day"]) for r in rows] == list(range(2, 91)), "clock")
    daily = np.array([[float(r[k]) for k in ("GPP", "NPP")] for r in rows])
    return np.add.reduceat(daily, (0, 30, 58), axis=0)


def recover(truth, estimates):
    """Keep the two local gradient probes off the five-point search grid."""
    for label, months in (("march", slice(2, 3)), ("early", slice(0, 2)), ("all", slice(None))):
        for field, columns in (("GPP", slice(0, 1)), ("NPP", slice(1, 2)), ("joint", slice(None))):
            for goal in GRID:
                for anchored in (False, True):
                    offset = truth[0] - estimates[0] if anchored else 0
                    losses = [np.sum((estimates[d] + offset - truth[goal])[months, columns] ** 2) for d in GRID]
                    chosen = GRID[np.argmin(losses)]
                    error = truth[chosen] - truth[goal]
                    yield dict(
                        period=label,
                        field=field,
                        anchored=int(anchored),
                        goal=goal,
                        chosen=chosen,
                        margin=np.sort(losses)[1] - min(losses),
                        sse=min(losses),
                        baseline_sse=losses[GRID.index(0.0)],
                        returned_sse=np.sum(error[months, columns] ** 2),
                        returned_march_gpp=error[2, 0],
                        returned_march_npp=error[2, 1],
                    )


def run(args):
    parent = args.input
    teacher, replay = parent / "teacher", parent / "replay"
    t, r = [json.loads((p / "run.json").read_bytes()) for p in (teacher, replay)]
    verify(t["inputs"] == r["inputs"] and t["runtime"]["packages"]["jax"] == r["jax"], "inputs")
    verify(sha((replay / "days.csv").read_bytes()) == r["days"], "replay")
    daily = read(replay / "days.csv")
    totals, diffs = [], []
    truth, predictions = {}, {}
    for delta in [0.0] + [x for h in STEPS for x in (h, -h)]:
        path = teacher / f"arm_{delta}.csv"
        verify(sha(path.read_bytes()) == t["arms"][path.name], "teacher")
        actual = read(path)
        verify(all(float(v["delta"]) == delta for v in actual), "parameter")
        free = [v for v in daily if v["window"] == "free" and float(v["delta"]) == delta]
        truth[delta], predictions[delta] = vector(actual), vector(free)
        for name, rows, values in (("teacher", actual, truth), ("prototype", free, predictions)):
            for i, month in enumerate(("Jan", "Feb", "Mar")):
                a, b = ((0, 30), (30, 58), (58, 89))[i]
                part = rows[a:b]
                totals.append(
                    dict(
                        model=name,
                        delta=delta,
                        month=month,
                        gpp=values[delta][i, 0],
                        npp=values[delta][i, 1],
                        water=part[-1]["water"],
                        mask=part[-1]["mask"],
                        zero_days=sum(float(v["GPP"]) == 0 for v in part),
                        zero_error=sum(
                            (float(x["GPP"]) == 0) != (float(y["GPP"]) == 0)
                            for x, y in zip(part, actual[a:b], strict=True)
                        ),
                    )
                )
    sensitivity = read(parent / "checks/sensitivity.csv")
    for h in STEPS:
        for j, field in enumerate(("GPP", "NPP")):
            (row,) = [v for v in sensitivity if v["field"] == field and float(v["h"]) == h and v["month"] == "Mar"]
            np.testing.assert_allclose(
                [predictions[k][2, j] for k in (0, h, -h)],
                [float(row[k]) for k in ("base", "plus", "minus")],
                atol=1e-8,
                rtol=0,
            )
            out = dict(h=h, field=field, jvp=float(row["ad"]))
            for label, v in (("teacher", truth), ("prototype", predictions)):
                out[label + "_plus"] = v[h][2, j] - v[0][2, j]
                out[label + "_minus"] = v[-h][2, j] - v[0][2, j]
                out[label + "_fd"] = (v[h][2, j] - v[-h][2, j]) / (2 * h)
            diffs.append(out)
    verify(all(v["goal"] == v["chosen"] and v["margin"] > 0 for v in recover(truth, truth)), "self recovery")
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "months.csv", totals)
    write_csv(args.output / "responses.csv", diffs)
    write_csv(args.output / "recovery.csv", list(recover(truth, predictions)))
    info = dict(
        command=sys.argv,
        python=sys.executable,
        source=sha(Path(__file__).read_bytes()),
        inputs={
            p: sha((parent / p).read_bytes()) for p in ("teacher/run.json", "replay/run.json", "checks/sensitivity.csv")
        },
        cpu_s=time.process_time(),
    )
    (args.output / "run.json").write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    run(cli.parse_args())
