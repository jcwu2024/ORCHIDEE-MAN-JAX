"""One further 28-day D7C continuation for the first leaf-age threshold.

Also align the 141 physical reference clock d367..393 inside a 28-day window.
No new cold spin, no extended parameter history or teacher restart.
"""

import csv

import jax
import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run, teacher50_source
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import eco_case, experiment
from . import inputs, inventory, sweep

END = inputs.N + sweep.WIDTH


def extended(src, s):
    case = src.case(s)
    row, folder, use = src.binding(s)
    path = folder / use["stages"]["input"]
    r = store.sealed(path, row["input_sha"])[0]
    start = pkg.rebuild(pkg.read_npz(path / "initial.npz", r["initial"]))
    block = pkg.read_npz(path / "half-1965.npz", r["blocks"]["1965"]["half"])
    days = teacher50_source.check_weather(block, r["years"][:5], start)
    digest = src.ev["sites"][s]["modes"]["signed"]["digest"]
    path = src.eval_path / s / "signed.npz"
    verify(sha(path.read_bytes()) == digest, "signed D7C")
    src.record["inputs"][s]["forecast"] = digest
    with np.load(path, allow_pickle=False) as f:
        expected = f["obs"][:END]
    return case._replace(days=compact_run.interval(days, 0, 0, END)), expected


def run(args, record):
    """Read the cohorts entering turnover, compare against the original signed network."""
    src = inputs.Frozen(args.root, record)
    invoke = eco_case.execute(record)
    p, norm = src.weights()
    record.update(windows={}, width=sweep.WIDTH, steps=list(sweep.STEPS), masks={})
    report = args.output / "events.tsv"
    with report.open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow("site_start parameter h sign mask total first_offset1 slot_or_index layer base side".split())
        for s in inputs.SITES:
            case, expected = extended(src, s)
            data = inputs.load(args, record, s)
            for start in (367, 391) if s == inputs.WARM else (391,):
                label = f"{s}_{start}"
                values = eco_case.device(*sweep.window(case, data, start), p, norm)
                daily = expected[start - 1 : start - 1 + sweep.WIDTH]
                fields = sweep.sweep(invoke, record, label, values, daily, writer)
                a = jax.device_get(invoke("events", sweep.component, label, *values, np.ones(4)))
                inventory.checks(a)
                trigger = np.argwhere(a["age"] > 365)
                first = [int(trigger[0, 0] + start), int(trigger[0, 1] + 1)] if trigger.size else []
                info = dict(
                    first=first,
                    active=int(len(trigger)),
                    distance=float(abs(a["age"] - 365).min()),
                    min_age=float(a["age"][:, -1].min()),
                    max_age=float(a["age"].max()),
                )
                record["masks"][label] = info
                print(label, info, flush=True)
                fields["nominal"] = {
                    k: a[k]
                    for k in ("age", "cohort", "turnover", "wet", "amount", "gate", "roots", "h", "balance", "demand")
                }
                inputs.write(args.output, record, label, fields)
    record["events"] = sha(report.read_bytes())
    src.finish()


if __name__ == "__main__":
    experiment.execute(run, candidate=True)
