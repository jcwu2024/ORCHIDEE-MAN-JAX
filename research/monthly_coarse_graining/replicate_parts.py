"""Descriptive D13 F loss terms from existing JSON logs. No trajectories, fitting or additional scoring."""

import argparse
import json
import math
import tarfile
from pathlib import Path
from statistics import fmean, median

from . import replicate_tables as tb
from .delivery_capture import sha, verify

# daily_joint.carbon_terms followed by rooted_boundary.losses in projection_fit.original.
CARBON = ("daily_flux", "monthly_flux", "annual_flux", "stocks", "endpoints")
WATER = (
    "root_supply_gate",
    "soil_gate",
    "supply",
    "growth",
    "humidity",
    "temperature",
    "profile",
    "positive_profile",
    "moisture",
    "roots",
)


def location(root, name, doc):
    seed, arm, k = name.split("-")
    if seed == "s43" and k == "F1":
        token = tb.plan.prior.history()["run"]["arms"][arm]["fit"]
        return (
            root / "canopy_7fac24de/archive/epoch/epoch.tar",
            f"outputs/research/hybrid-canopy-7fac24de/epoch-01/{arm}/fit/",
            token,
        )
    if seed == "s43" and k in ("F2", "F3"):
        tag = arm + "-" + k
        token = tb.plan.history()["packages"][tag]["fit"]
        return (
            root / f"succession_67abc5fd/archive/{tag}/{tag}.tar",
            f"outputs/research/hybrid-succession-67abc5fd/run-01/{tag}/fit/",
            token,
        )
    lane = tb.rx.EPOCHS[name][0]
    return (
        root / f"replicate_18ece7ee/archive/{name}/{name}.tar",
        tb.rx.OUT + lane + "-01/" + name + "/fit/",
        doc["packages"][name]["fit"],
    )


def parts(root, doc, trained):
    name = trained["model"]
    path, prefix, pin = location(root, name, doc)
    legacy = path.name == "epoch.tar"
    order = tb.plan.schedule(trained["stage"])["order"]
    stats, grad, closures = [], [], []
    with tarfile.open(path, "r:") as z:

        def read(k):
            item = z.getmember(prefix + k)
            verify(item.isreg() and 0 < item.size < 2**20, "not a small receipt")
            data = z.extractfile(item).read()
            return json.loads(data), sha(data)

        run, check = read("run.json" if legacy else "release/run.json")
        verify(pin == check and run["config"]["order"] == order and not run["pilot"], "receipt")
        last = None
        for i, sites in enumerate(order, 1):
            row, check = read(f"batch-{i:03}" + ("/run.json" if legacy else ".json"))
            verify(row["previous"] == last and row["batch"] == i and row["sites"] == sites, "batch chain")
            last = check
            (event,) = row["records"]
            if not event["updated"]:
                continue
            values = event["parts"]
            carbon, water = fmean(values[:5]), fmean(values[5:])
            verify(
                len(values) == 15
                and len(event["loss"]) == len(sites)
                and math.isclose(fmean(event["loss"]), carbon + water, rel_tol=1e-12, abs_tol=1e-12),
                "component identity",
            )
            stats.extend([values] * len(sites))
            grad.append(event["grad_norm"])
            verify(len(event["diagnostics"]) == 50, "year count")
            closures.extend(float(x[7]) for year in event["diagnostics"] for x in year)
        verify(
            last == run["last"] and len(grad) == int(trained["updates"]) and len(stats) == int(trained["stations"]),
            "terminal",
        )
    avg = list(map(fmean, zip(*stats, strict=True)))
    carbon, water = fmean(avg[:5]), fmean(avg[5:])
    verify(math.isclose(carbon + water, float(trained["loss"]), abs_tol=1e-12, rel_tol=1e-12), "site-weighted loss")
    verify(len(closures) == 50 * len(stats) and all(0 <= x < 1e-8 for x in closures), "carbon closure")
    return dict(
        model=name,
        stations=len(stats),
        updates=len(grad),
        clipped_batches=sum(x > 1 for x in grad),
        median_preclip_norm=median(grad),
        max_abs_live_residual=max(closures),
        carbon=carbon,
        hydro=water,
        **dict(zip(CARBON + WATER, avg, strict=True)),
        fit=pin,
    )


def run(root, summary, dest):
    doc, rows = tb.read_summary(summary, "training")
    output = [parts(root, doc, x) for x in rows["training"] if x["stage"].startswith("F")]
    verify(doc["partial"] or len(output) == 22, "endpoint total")
    print(len(output), tb.save(dest, output), max(q["max_abs_live_residual"] for q in output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "summary", "dest"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    run(a.root, a.summary, a.dest)
